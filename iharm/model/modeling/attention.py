import os
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Any, Union, Callable
from torch.nn.modules.transformer import _get_activation_fn

# XFORMERS_ENABLED = os.environ.get("XFORMERS_DISABLED") is None
# try:
#     if XFORMERS_ENABLED:
#         from xformers.ops import memory_efficient_attention, unbind
#
#         XFORMERS_AVAILABLE = True
#         warnings.warn("xFormers is available (Attention)")
#     else:
#         warnings.warn("xFormers is disabled (Attention)")
#         raise ImportError
# except ImportError:
#     XFORMERS_AVAILABLE = False
#     warnings.warn("xFormers is not available (Attention)")


class LocalAttention(nn.Module):
    def __init__(self, dims_in, num_heads=8, bias=True):
        super(LocalAttention, self).__init__()
        self.num_heads = num_heads
        self.q_conv = nn.Conv2d(in_channels=dims_in, out_channels=dims_in, kernel_size=1, bias=bias)
        self.k_conv = nn.Conv2d(in_channels=dims_in, out_channels=dims_in, kernel_size=1, bias=bias)
        self.v_conv = nn.Conv2d(in_channels=dims_in, out_channels=dims_in, kernel_size=1, bias=bias)

        self.fusion_conv = nn.Conv2d(in_channels=2 * dims_in, out_channels=dims_in, kernel_size=1, bias=bias)

    def forward(self, x, mask):
        mask = F.interpolate(mask.detach(), size=x.size()[2:], mode='bilinear')
        B, C, H, W = x.shape

        num = H * W

        q = self.q_conv(x)
        k = self.k_conv(x)
        v = self.v_conv(x)

        q = q.contiguous().view(B * self.num_heads, -1, num).permute(0, 2, 1)  # (Bh, N, E)
        k = k.contiguous().view(B * self.num_heads, -1, num).permute(0, 2, 1)  # (Bh, N, E)
        v = v.contiguous().view(B * self.num_heads, -1, num).permute(0, 2, 1)  # (Bh, N, E)

        E = q.shape[-1]
        q = q / math.sqrt(E)
        # (Bh, N, E) x (Bh, E, N) -> (Bh, N, N)
        attn = torch.bmm(q, k.transpose(-2, -1))
        attn = attn.softmax(dim=-1)

        fuse_feat = torch.bmm(attn, v)  # (Bh, N, E)
        fuse_feat = fuse_feat.permute(0, 2, 1).contiguous().view(B, C, H, W)

        hybrid_feat = torch.cat((x, fuse_feat), 1)
        hybrid_feat = self.fusion_conv(hybrid_feat)

        return hybrid_feat * mask + x * (1 - mask)


class CrossAttention(nn.Module):
    def __init__(
            self,
            dim: int,
            dim_q: int,
            dim_k: int,
            dim_v: int,
            num_heads: int = 8,
            bias: bool = True,
            attn_drop: float = 0.0,
            proj_drop: float = 0.0,
            device=None,
            dtype=None,
            batch_first=False,
    ) -> None:
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.to_q = nn.Linear(dim_q, dim, bias=bias)
        self.to_k = nn.Linear(dim_k, dim, bias=bias)
        self.to_v = nn.Linear(dim_v, dim, bias=bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.out_proj = torch.nn.modules.linear.NonDynamicallyQuantizableLinear(dim, dim, bias=bias, **factory_kwargs)
        self.proj_drop = nn.Dropout(proj_drop)
        self.batch_first = batch_first

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:

        # N, B, C
        if not self.batch_first:
            q, k, v = (x.transpose(1, 0) for x in (q, k, v))

        B, N, _ = q.shape
        head_dim = self.dim // self.num_heads

        q = self.to_q(q).reshape(B, N, self.num_heads, head_dim)  # [B, N, nh, C/nh]
        k = self.to_k(k).reshape(B, N, self.num_heads, head_dim)  # [B, M, nh, C/nh]
        v = self.to_v(v).reshape(B, N, self.num_heads, head_dim)  # [B, M, nh, C/nh]

        q_scaled = q / math.sqrt(head_dim)
        attn = q_scaled @ k.transpose(-2, -1)  # [B, nh, N, M]

        attn = attn.softmax(dim=-1)  # [B, nh, N, M]
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, -1)  # [B, nh, N, M] @ [B, nh, M, C/nh] --> [B, nh, N, C/nh] --> [B, N, nh, C/nh] --> [B, N, C]
        x = self.out_proj(x)
        x = self.proj_drop(x)

        if not self.batch_first:
            x = x.transpose(1, 0)

        return x


class MemEffCrossAttention(CrossAttention):
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_bias=None) -> torch.Tensor:
        if not XFORMERS_AVAILABLE:
            if attn_bias is not None:
                raise AssertionError("xFormers is required for using nested tensors")
            return super().forward(x)

        # N, B, C
        if not self.batch_first:
            q, k, v = (x.transpose(1, 0) for x in (q, k, v))

        B, N, _ = q.shape
        head_dim = self.dim // self.num_heads

        q = self.to_q(q).reshape(B, N, self.num_heads, head_dim)  # [B, N, nh, C/nh]
        k = self.to_k(k).reshape(B, N, self.num_heads, head_dim)  # [B, M, nh, C/nh]
        v = self.to_v(v).reshape(B, N, self.num_heads, head_dim)  # [B, M, nh, C/nh]

        q_scaled = q / math.sqrt(head_dim)

        x = memory_efficient_attention(q_scaled, k, v, attn_bias=attn_bias)

        x = x.reshape(B, N, -1)  # (B, N, C)

        x = self.out_proj(x)
        x = self.proj_drop(x)

        if not self.batch_first:
            x = x.transpose(1, 0)

        return x



class MemEffTransformerEncoderLayer(nn.Module):
    r"""TransformerEncoderLayer is made up of self-attn and feedforward network.
    This standard encoder layer is based on the paper "Attention Is All You Need".
    Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez,
    Lukasz Kaiser, and Illia Polosukhin. 2017. Attention is all you need. In Advances in
    Neural Information Processing Systems, pages 6000-6010. Users may modify or implement
    in a different way during application.

    TransformerEncoderLayer can handle either traditional torch.tensor inputs,
    or Nested Tensor inputs.  Derived classes are expected to similarly accept
    both input formats.  (Not all combinations of inputs are currently
    supported by TransformerEncoderLayer while Nested Tensor is in prototype
    state.)

    If you are implementing a custom layer, you may derive it either from
    the Module or TransformerEncoderLayer class.  If your custom layer
    supports both torch.Tensors and Nested Tensors inputs, make its
    implementation a derived class of TransformerEncoderLayer. If your custom
    Layer supports only torch.Tensor inputs, derive its implementation from
    Module.

    Args:
        d_model: the number of expected features in the input (required).
        nhead: the number of heads in the multiheadattention models (required).
        dim_feedforward: the dimension of the feedforward network model (default=2048).
        dropout: the dropout value (default=0.1).
        activation: the activation function of the intermediate layer, can be a string
            ("relu" or "gelu") or a unary callable. Default: relu
        layer_norm_eps: the eps value in layer normalization components (default=1e-5).
        batch_first: If ``True``, then the input and output tensors are provided
            as (batch, seq, feature). Default: ``False`` (seq, batch, feature).
        norm_first: if ``True``, layer norm is done prior to attention and feedforward
            operations, respectively. Otherwise it's done after. Default: ``False`` (after).
        bias: If set to ``False``, ``Linear`` and ``LayerNorm`` layers will not learn an additive
            bias. Default: ``True``.

    Examples::
        >>> encoder_layer = nn.TransformerEncoderLayer(d_model=512, nhead=8)
        >>> src = torch.rand(10, 32, 512)
        >>> out = encoder_layer(src)

    Alternatively, when ``batch_first`` is ``True``:
        >>> encoder_layer = nn.TransformerEncoderLayer(d_model=512, nhead=8, batch_first=True)
        >>> src = torch.rand(32, 10, 512)
        >>> out = encoder_layer(src)

    Fast path:
        forward() will use a special optimized implementation described in
        `FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness`_ if all of the following
        conditions are met:

        - Either autograd is disabled (using ``torch.inference_mode`` or ``torch.no_grad``) or no tensor
          argument ``requires_grad``
        - training is disabled (using ``.eval()``)
        - batch_first is ``True`` and the input is batched (i.e., ``src.dim() == 3``)
        - activation is one of: ``"relu"``, ``"gelu"``, ``torch.functional.relu``, or ``torch.functional.gelu``
        - at most one of ``src_mask`` and ``src_key_padding_mask`` is passed
        - if src is a `NestedTensor <https://pytorch.org/docs/stable/nested.html>`_, neither ``src_mask``
          nor ``src_key_padding_mask`` is passed
        - the two ``LayerNorm`` instances have a consistent ``eps`` value (this will naturally be the case
          unless the caller has manually modified one without modifying the other)

        If the optimized implementation is in use, a
        `NestedTensor <https://pytorch.org/docs/stable/nested.html>`_ can be
        passed for ``src`` to represent padding more efficiently than using a padding
        mask. In this case, a `NestedTensor <https://pytorch.org/docs/stable/nested.html>`_ will be
        returned, and an additional speedup proportional to the fraction of the input that
        is padding can be expected.

        .. _`FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness`:
         https://arxiv.org/abs/2205.14135

    """
    __constants__ = ['norm_first']

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1,
                 activation: Union[str, Callable[[torch.Tensor], torch.Tensor]] = F.relu,
                 layer_norm_eps: float = 1e-5, batch_first: bool = False, norm_first: bool = False,
                 bias: bool = True, device=None, dtype=None) -> None:
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        # self.self_attn = torch.nn.MultiheadAttention(d_model, nhead, dropout=dropout,
        #                                     bias=bias, batch_first=batch_first,
        #                                     **factory_kwargs)

        self.self_attn = MemEffCrossAttention(dim=d_model, dim_q=d_model, dim_k=d_model, dim_v=d_model,
                                              num_heads=nhead, attn_drop=dropout,
                                            bias=bias, batch_first=batch_first)

        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=bias, **factory_kwargs)

        self.norm_first = norm_first
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        # Legacy string support for activation function.
        if isinstance(activation, str):
            activation = _get_activation_fn(activation)

        # We can't test self.activation in forward() in TorchScript,
        # so stash some information about it instead.
        if activation is F.relu or isinstance(activation, torch.nn.ReLU):
            self.activation_relu_or_gelu = 1
        elif activation is F.gelu or isinstance(activation, torch.nn.GELU):
            self.activation_relu_or_gelu = 2
        else:
            self.activation_relu_or_gelu = 0
        self.activation = activation

    def __setstate__(self, state):
        super().__setstate__(state)
        if not hasattr(self, 'activation'):
            self.activation = F.relu


    def forward(
            self,
            src: torch.Tensor,
            src_mask: Optional[torch.Tensor] = None,
            src_key_padding_mask: Optional[torch.Tensor] = None,
            is_causal: bool = False) -> torch.Tensor:
        r"""Pass the input through the encoder layer.

        Args:
            src: the sequence to the encoder layer (required).
            src_mask: the mask for the src sequence (optional).
            src_key_padding_mask: the mask for the src keys per batch (optional).
            is_causal: If specified, applies a causal mask as ``src mask``.
                Default: ``False``.
                Warning:
                ``is_causal`` provides a hint that ``src_mask`` is the
                causal mask. Providing incorrect hints can result in
                incorrect execution, including forward and backward
                compatibility.

        Shape:
            see the docs in Transformer class.
        """
        src_key_padding_mask = F._canonical_mask(
            mask=src_key_padding_mask,
            mask_name="src_key_padding_mask",
            other_type=F._none_or_dtype(src_mask),
            other_name="src_mask",
            target_type=src.dtype
        )

        src_mask = F._canonical_mask(
            mask=src_mask,
            mask_name="src_mask",
            other_type=None,
            other_name="",
            target_type=src.dtype,
            check_other=False,
        )

        x = src
        if self.norm_first:
            x = x + self._sa_block(self.norm1(x), src_mask, src_key_padding_mask, is_causal=is_causal)
            x = x + self._ff_block(self.norm2(x))
        else:
            x = self.norm1(x + self._sa_block(x, src_mask, src_key_padding_mask, is_causal=is_causal))
            x = self.norm2(x + self._ff_block(x))

        return x

    # self-attention block
    def _sa_block(self, x: torch.Tensor,
                  attn_mask: Optional[torch.Tensor], key_padding_mask: Optional[torch.Tensor], is_causal: bool = False) -> torch.Tensor:
        x = self.self_attn(x, x, x)
        return self.dropout1(x)

    # feed forward block
    def _ff_block(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout2(x)


if __name__ == '__main__':
    ksize = 4
    tr_r_enc_head = 2
    tr_r_enc_layers = 9
    input_nc = 3
    dim_forward = 2
    tr_act = 'gelu'
    dim = 256
    model = MemEffTransformerEncoderLayer(dim, nhead=tr_r_enc_head, dim_feedforward=dim * dim_forward, activation=tr_act)
