import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial

from iharm.model.base.ssam_model import SpatialSeparatedAttention
from iharm.model.modeling.conv_autoencoder import ConvEncoder, DeconvDecoderUpsample
from iharm.model.modeling.unet import UNetEncoder, UNetDecoderUpsample
from iharm.model.modeling.vit_base import ViT_encoder, ViT_decoder
from poslut import poslut_transform, ailut_transform, lut_transform
from iharm.model.modeling.seplut.lut import lut_transform, LUT1DGenerator, LUT3DGenerator
import matplotlib.pyplot as plt


class AdaIntModule(nn.Module):
    r"""The Adaptive Interval Learning (AdaInt) module (mapping g).

    It consists of a single fully-connected layer and some post-process operations.

    Args:
        n_colors (int): Number of input color channels.
        n_vertices (int): Number of sampling points along each lattice dimension.
        n_feats (int): Dimension of the input image representation vector.
        adaint_share (bool, optional): Whether to enable Share-AdaInt. Default: False.
    """

    def __init__(self, n_colors, n_vertices, n_feats, adaint_share=False) -> None:
        super().__init__()
        repeat_factor = n_colors if not adaint_share else 1
        self.intervals_generator = nn.Linear(
            n_feats, (n_vertices - 1) * repeat_factor)

        self.n_colors = n_colors
        self.n_vertices = n_vertices
        self.adaint_share = adaint_share

    def init_weights(self):
        r"""Init weights for models.

        We use all-zero and all-one initializations for its weights and bias, respectively.
        """
        nn.init.zeros_(self.intervals_generator.weight)
        nn.init.ones_(self.intervals_generator.bias)

    def forward(self, x):
        r"""Forward function for AdaInt module.

        Args:
            x (tensor): Input image representation, shape (b, f).
        Returns:
            Tensor: Sampling coordinates along each lattice dimension, shape (b, c, d).
        """
        x = x.view(x.shape[0], -1)
        intervals = self.intervals_generator(x).view(
            x.shape[0], -1, self.n_vertices - 1)
        if self.adaint_share:
            intervals = intervals.repeat_interleave(self.n_colors, dim=1)
        intervals = intervals.softmax(-1)
        vertices = F.pad(intervals.cumsum(-1), (1, 0), 'constant', 0)
        return vertices

class AdaIntNet(nn.Module):

    def __init__(
            self,
            backbone_type='idih',
            input_normalization={'mean': [.485, .456, .406], 'std': [.229, .224, .225]},
            linear_num=8, clamp=True, color_space='RGB', use_attn=False,
            depth=4, norm_layer=nn.BatchNorm2d, batchnorm_from=0, attend_from=-1,
            image_fusion=False, ch=64, max_channels=512, attention_mid_k=2.0,
            backbone_from=-1, backbone_channels=None, backbone_mode='',
    ):
        super(AdaIntNet, self).__init__()

        self.linear_num = linear_num
        self.clamp = clamp
        self.color_space = color_space
        self.use_attn = use_attn

        self.mean = torch.tensor(input_normalization['mean'], dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(input_normalization['std'], dtype=torch.float32).view(1, 3, 1, 1)

        self.dims = 3 * self.linear_num

        self.backbone_type = backbone_type
        input_dim = 32
        bottom_dim = 256
        if backbone_type == 'idih':
            self.encoder = ConvEncoder(
                depth, ch,
                norm_layer, batchnorm_from, max_channels,
                backbone_from, backbone_channels, backbone_mode
            )
            self.decoder = DeconvDecoderUpsample(depth, self.encoder.blocks_channels, norm_layer, attend_from,
                                                 image_fusion)
            input_dim = 32
        elif backbone_type == 'ssam':
            print('depth', depth)
            self.encoder = UNetEncoder(
                depth, ch,
                norm_layer, batchnorm_from, max_channels,
                backbone_from, backbone_channels, backbone_mode
            )
            self.decoder = UNetDecoderUpsample(
                depth, self.encoder.block_channels,
                norm_layer,
                attention_layer=partial(SpatialSeparatedAttention, mid_k=attention_mid_k),
                attend_from=attend_from,
                image_fusion=image_fusion
            )
            input_dim = 32
        elif backbone_type == 'ViT':
            input_dim = 12
            self.encoder = ViT_encoder()
            self.decoder = nn.Identity()

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        en_adaint = True

        # mapping h
        n_colors = 3
        n_vertices = 33
        n_ranks = 5
        self.lut_generator = LUT3DGenerator(
            n_colors, n_vertices, bottom_dim, n_ranks)

        # mapping g
        en_adaint_share = False
        self.adaint = AdaIntModule(
            n_colors, n_vertices, bottom_dim, en_adaint_share)

        sparse_factor = 0.0001
        smooth_factor = 0
        monotonicity_factor = 10.0
        self.n_ranks = n_ranks
        self.n_colors = n_colors
        self.n_vertices = n_vertices
        self.en_adaint = en_adaint
        self.sparse_factor = sparse_factor
        self.smooth_factor = smooth_factor
        self.monotonicity_factor = monotonicity_factor

    def init_device(self, input_device):
        self.device = input_device
        self.mean = self.mean.to(self.device)
        self.std = self.std.to(self.device)

    def normalize(self, tensor):
        self.init_device(tensor.device)
        return (tensor - self.mean) / self.std

    def denormalize(self, tensor):
        self.init_device(tensor.device)
        return tensor * self.std + self.mean

    def color_trans(self, image, luts, vertices):

        out = ailut_transform(image, luts, vertices)

        if self.clamp:
            out = torch.clamp(out, 0, 1)
        out = self.normalize(out)

        return out

    def forward(self, image, image_fullres=None, mask=None, mask_fullres=None, backbone_features=None):

        # Low resolution branch
        x = torch.cat((image, mask), dim=1)

        # context vector: (b, f)
        intermediates = self.encoder(x, backbone_features)
        codes = self.avgpool(intermediates[0]).reshape(x.shape[0], -1)

        # generate 3D LUTs
        weights, luts = self.lut_generator(codes)  # (b, m), T: (b, c, d, d, d)
        basis_luts = self.lut_generator.get_basis_luts()

        # generate intervals
        vertices = self.adaint(codes)  # \hat{P}: (b, c, d)

        output_lowres = self.color_trans(self.denormalize(image), luts, vertices)

        attention_map = mask
        output_lowres = output_lowres * attention_map + image * (1 - attention_map)

        outputs = dict()
        outputs['images'] = output_lowres
        outputs['weights'] = weights
        outputs['basis_luts'] = basis_luts
        outputs['attention'] = attention_map

        # Full resolution branch
        if torch.is_tensor(image_fullres):
            fr_imgs = [image_fullres]
            fr_masks = [mask_fullres]
            idx = [[n for n in range(image_fullres.shape[0])]]
        else:
            fr_imgs = [img_fr.unsqueeze(0).to(image.get_device()) for img_fr in image_fullres]
            fr_masks = [mask_fr.unsqueeze(0).to(image.get_device()) for mask_fr in mask_fullres]
            idx = [[n] for n in range(len(image_fullres))]

        out_fr = []
        for id, fr_img, fr_mask in zip(idx, fr_imgs, fr_masks):
            output_fullres = self.color_trans(self.denormalize(fr_img), luts[id], vertices[id])
            output_fullres = output_fullres * fr_mask + fr_img * (1 - fr_mask)
            out_fr.append(output_fullres.squeeze())

        if len(out_fr) == 1:
            out_fr = out_fr[0]
        outputs['images_fullres'] = out_fr

        return outputs

