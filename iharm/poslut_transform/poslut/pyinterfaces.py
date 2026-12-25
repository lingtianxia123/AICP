from typing import Tuple

import torch
from torch.cuda.amp import custom_fwd, custom_bwd

from ._ext import (
    lut_cforward, lut_cbackward,
    ailut_cforward, ailut_cbackward,
    poslut_cforward, poslut_cbackward,
    adalut_cforward, adalut_cbackward
)


class LUTTransformFunction(torch.autograd.Function):

    @staticmethod
    @custom_fwd(cast_inputs=torch.float32)
    def forward(ctx,
                img: torch.Tensor,
                lut: torch.Tensor) -> torch.Tensor:

        img = img.contiguous()
        lut = lut.contiguous()

        assert img.ndimension() == 4, \
            "only support 2D image with batch and channel dimensions (4D tensor)"
        assert lut.ndimension() in [5], \
            "only support 3D lookup table with batch dimension (5D tensor)"

        output = img.new_zeros((img.size(0), lut.size(1), img.size(2), img.size(3)))
        lut_cforward(img, lut, output)

        ctx.save_for_backward(img, lut)

        return output

    @staticmethod
    @custom_bwd
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor]:

        grad_output = grad_output.contiguous()

        img, lut = ctx.saved_tensors

        grad_img = torch.zeros_like(img)
        grad_lut = torch.zeros_like(lut)

        lut_cbackward(grad_output, img, lut, grad_img, grad_lut)

        return grad_img, grad_lut


class AiLUTTransformFunction(torch.autograd.Function):

    @staticmethod
    @custom_fwd(cast_inputs=torch.float32)
    def forward(ctx,
                img: torch.Tensor,
                lut: torch.Tensor,
                vertices: torch.tensor) -> torch.Tensor:

        img = img.contiguous()
        lut = lut.contiguous()
        vertices = vertices.contiguous()

        assert img.ndimension() == 4, \
            "only support 2D image with batch and channel dimensions (4D tensor)"
        assert lut.ndimension() in [5], \
            "only support 3D lookup table with batch dimension (5D tensor)"
        assert vertices.ndimension() == 3, \
            "only support 1D vertices list with batch and channel dimensions (3D tensor)"

        output = img.new_zeros((img.size(0), lut.size(1), img.size(2), img.size(3)))
        ailut_cforward(img, lut, vertices, output)

        ctx.save_for_backward(img, lut, vertices)

        return output

    @staticmethod
    @custom_bwd
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor]:

        grad_output = grad_output.contiguous()

        img, lut, vertices = ctx.saved_tensors

        grad_img = torch.zeros_like(img)
        grad_lut = torch.zeros_like(lut)
        grad_ver = torch.zeros_like(vertices)

        ailut_cbackward(grad_output, img, lut, vertices,
            grad_img, grad_lut, grad_ver)

        return grad_img, grad_lut, grad_ver


class PosLUTTransformFunction(torch.autograd.Function):

    r"""Position-dependent 3D Lookup Table Transform.

    Args:
        img (torch.Tensor): input image of shape (b, 3, h, w).  3: (coord_w, coord_h, color_value)
        lut (torch.Tensor): output values of the 3D LUT, shape (b, c_lut, d_c, d_h, d_w).
        vertices (torch.Tensor): sampling coordinates along each dimension of the 3D LUT, shape (b, d_h, d_w, d_c).
    Returns:
        torch.Tensor: transformed image of shape (b, h, w, 3d).
    """

    @staticmethod
    @custom_fwd(cast_inputs=torch.float32)
    def forward(ctx,
                img: torch.Tensor,
                lut: torch.Tensor,
                vertices: torch.tensor) -> torch.Tensor:

        img = img.contiguous()
        lut = lut.contiguous()
        vertices = vertices.contiguous()

        assert img.ndimension() == 4, \
            "only support 2D image with batch and channel dimensions (4D tensor)"
        assert lut.ndimension() in [5], \
            "only support 3D lookup table with batch dimension (5D tensor)"
        assert vertices.ndimension() == 4, \
            "only support 3D vertices list with batch and channel dimensions (4D tensor)"
        assert img.size(1) == 3, \
            "Input image must have 3 channels (coord_w, coord_h, color_value)"
        assert lut.size(2) == vertices.size(3), \
            "LUT depth (dim 2) must match vertex map depth (dim 3)"
        assert lut.size(3) == vertices.size(1), \
            "LUT height (dim 3) must match vertex map height (dim 1)"
        assert lut.size(4) == vertices.size(2), \
            "LUT width (dim 4) must match vertex map width (dim 2)"

        assert torch.min(img) >= - 1e-4 and torch.max(img) <= 1.0 + 1e-4, \
            f"Input image values must be in [0, 1], but got range [{torch.min(img).item():.4f}, {torch.max(img).item():.4f}]"
        assert torch.min(vertices) >= - 1e-4 and torch.max(vertices) <= 1.0 + 1e-4, \
            f"Vertices must be in [0, 1], but got range [{torch.min(vertices).item():.4f}, {torch.max(vertices).item():.4f}]"

        output = img.new_zeros((img.size(0), lut.size(1), img.size(2), img.size(3)))
        poslut_cforward(img, lut, vertices, output)

        ctx.save_for_backward(img, lut, vertices)

        return output

    @staticmethod
    @custom_bwd
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor]:

        grad_output = grad_output.contiguous()

        img, lut, vertices = ctx.saved_tensors

        grad_img = torch.zeros_like(img)
        grad_lut = torch.zeros_like(lut)
        grad_ver = torch.zeros_like(vertices)

        poslut_cbackward(grad_output, img, lut, vertices,
            grad_img, grad_lut, grad_ver)

        return grad_img, grad_lut, grad_ver


class AdaLUTTransformFunction(torch.autograd.Function):

    r"""Position-dependent 3D Lookup Table Transform.

    Args:
        img (torch.Tensor): input image of shape (b, 3, h, w).  3: (coord_w, coord_h, color_value)
        lut (torch.Tensor): output values of the 3D LUT, shape (b, c_lut, d_c, d_h, d_w).
        vertices_y (torch.Tensor): sampling coordinates along each dimension of the 3D LUT, shape (b, d_w, d_c, d_h).
        vertices_x (torch.Tensor): sampling coordinates along each dimension of the 3D LUT, shape (b, d_h, d_c, d_w).
        vertices_c (torch.Tensor): sampling coordinates along each dimension of the 3D LUT, shape (b, d_h, d_w, d_c).
    Returns:
        torch.Tensor: transformed image of shape (b, h, w, 3d).
    """

    @staticmethod
    @custom_fwd(cast_inputs=torch.float32)
    def forward(ctx,
                img: torch.Tensor,
                lut: torch.Tensor,
                vertices_y: torch.tensor,
                vertices_x: torch.tensor,
                vertices_c: torch.tensor) -> torch.Tensor:

        img = img.contiguous()
        lut = lut.contiguous()
        vertices_y = vertices_y.contiguous()
        vertices_x = vertices_x.contiguous()
        vertices_c = vertices_c.contiguous()

        assert img.ndimension() == 4, \
            "only support 2D image with batch and channel dimensions (4D tensor)"
        assert lut.ndimension() in [5], \
            "only support 3D lookup table with batch dimension (5D tensor)"
        assert vertices_y.ndimension() == 4, \
            "only support 3D vertices list with batch and channel dimensions (4D tensor)"
        assert vertices_x.ndimension() == 4, \
            "only support 3D vertices list with batch and channel dimensions (4D tensor)"
        assert vertices_c.ndimension() == 4, \
            "only support 3D vertices list with batch and channel dimensions (4D tensor)"
        assert img.size(1) == 3, \
            f"Input image must have 3 channels (coord_w, coord_h, color_value)"
        assert lut.size(3) == vertices_y.size(3), \
            f"LUT height {lut.size(3)} (dim 3) must match vertex_y map {vertices_y.size(3)} (dim 3)"
        assert lut.size(4) == vertices_x.size(3), \
            f"LUT width {lut.size(4)} (dim 4) must match vertex_x map {vertices_x.size(3)} (dim 3)"
        assert lut.size(2) == vertices_c.size(3), \
            f"LUT depth {lut.size(2)} (dim 2) must match vertex_c map {vertices_c.size(3)} (dim 3)"

        assert torch.min(img) >= - 1e-4 and torch.max(img) <= 1.0 + 1e-4, \
            f"Input image values must be in [0, 1], but got range [{torch.min(img).item():.4f}, {torch.max(img).item():.4f}]"
        assert torch.min(vertices_y) >= - 1e-4 and torch.max(vertices_y) <= 1.0 + 1e-4, \
            f"Vertices_y must be in [0, 1], but got range [{torch.min(vertices_y).item():.4f}, {torch.max(vertices_y).item():.4f}]"
        assert torch.min(vertices_x) >= - 1e-4 and torch.max(vertices_x) <= 1.0 + 1e-4, \
            f"Vertices_x must be in [0, 1], but got range [{torch.min(vertices_x).item():.4f}, {torch.max(vertices_x).item():.4f}]"
        assert torch.min(vertices_c) >= - 1e-4 and torch.max(vertices_c) <= 1.0 + 1e-4, \
            f"Vertices_c must be in [0, 1], but got range [{torch.min(vertices_c).item():.4f}, {torch.max(vertices_c).item():.4f}]"

        output = img.new_zeros((img.size(0), lut.size(1), img.size(2), img.size(3)))
        adalut_cforward(img, lut, vertices_y, vertices_x, vertices_c, output)

        ctx.save_for_backward(img, lut, vertices_y, vertices_x, vertices_c)

        return output

    @staticmethod
    @custom_bwd
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor]:

        grad_output = grad_output.contiguous()

        img, lut, vertices_y, vertices_x, vertices_c = ctx.saved_tensors

        grad_img = torch.zeros_like(img)
        grad_lut = torch.zeros_like(lut)
        grad_ver_y = torch.zeros_like(vertices_y)
        grad_ver_x = torch.zeros_like(vertices_x)
        grad_ver_c = torch.zeros_like(vertices_c)


        adalut_cbackward(grad_output, img, lut, vertices_y, vertices_x, vertices_c,
            grad_img, grad_lut, grad_ver_y, grad_ver_x, grad_ver_c)

        return grad_img, grad_lut, grad_ver_y, grad_ver_x, grad_ver_c


def lut_transform(
    img: torch.Tensor,
    lut: torch.Tensor) -> torch.Tensor:
    r"""Standard 3D Lookup Table Transform.

    Args:
        img (torch.Tensor): input image of shape (b, 3, h, w).
        lut (torch.Tensor): output values of the 3D LUT, shape (b, 3, d, d, d).
    Returns:
        torch.Tensor: transformed image of shape (b, 3, h, w).
    """
    return LUTTransformFunction.apply(img, lut)


def ailut_transform(
    img: torch.Tensor,
    lut: torch.Tensor,
    vertices: torch.Tensor) -> torch.Tensor:
    r"""Adaptive Interval 3D Lookup Table Transform (AiLUT-Transform).

    Args:
        img (torch.Tensor): input image of shape (b, 3, h, w).
        lut (torch.Tensor): output values of the 3D LUT, shape (b, 3, d, d, d).
        vertices (torch.Tensor): sampling coordinates along each dimension of
            the 3D LUT, shape (b, 3, d).
    Returns:
        torch.Tensor: transformed image of shape (b, 3, h, w).
    """
    return AiLUTTransformFunction.apply(img, lut, vertices)


def poslut_transform(
    img: torch.Tensor,
    lut: torch.Tensor,
    vertices: torch.Tensor) -> torch.Tensor:
    r"""Position-dependent 3D Lookup Table Transform.

    Args:
        img (torch.Tensor): input image of shape (b, 3, h, w).  3: (coord_w, coord_h, color_value)
        lut (torch.Tensor): output values of the 3D LUT, shape (b, c_lut, d_c, d_h, d_w).
        vertices (torch.Tensor): sampling coordinates along each position of
            the 3D LUT, shape (b, d_h, d_w, d_c).
    Returns:
        torch.Tensor: transformed image of shape (b, c_lut, h, w).
    """
    return PosLUTTransformFunction.apply(img, lut, vertices)


def adalut_transform(
    img: torch.Tensor,
    lut: torch.Tensor,
    vertices_y: torch.Tensor,
    vertices_x: torch.Tensor,
    vertices_c: torch.Tensor) -> torch.Tensor:
    r"""Full ada 3D Lookup Table Transform.

    Args:
        img (torch.Tensor): input image of shape (b, 3, h, w).  3: (coord_w, coord_h, color_value)
        lut (torch.Tensor): output values of the 3D LUT, shape (b, c_lut, d_c, d_h, d_w).
        vertices_y (torch.Tensor): sampling coordinates along each position of
            the 3D LUT, shape (b, d_w, d_c, d_h).
        vertices_x (torch.Tensor): sampling coordinates along each position of
            the 3D LUT, shape (b, d_h, d_c, d_w).
        vertices_c (torch.Tensor): sampling coordinates along each position of
            the 3D LUT, shape (b, d_h, d_w, d_c).
    Returns:
        torch.Tensor: transformed image of shape (b, c_lut, h, w).
    """
    return AdaLUTTransformFunction.apply(img, lut, vertices_y, vertices_x, vertices_c)