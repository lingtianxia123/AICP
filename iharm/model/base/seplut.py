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
from poslut import poslut_transform, ailut_transform
from iharm.model.modeling.seplut.lut import lut_transform, LUT1DGenerator, LUT3DGenerator
import matplotlib.pyplot as plt


# poslut 2025/06/23

class SepLutNet(nn.Module):

    def __init__(
            self,
            backbone_type='idih',
            input_normalization={'mean': [.485, .456, .406], 'std': [.229, .224, .225]},
            linear_num=8, clamp=True, color_space='RGB', use_attn=False,
            depth=4, norm_layer=nn.BatchNorm2d, batchnorm_from=0, attend_from=-1,
            image_fusion=False, ch=64, max_channels=512, attention_mid_k=2.0,
            backbone_from=-1, backbone_channels=None, backbone_mode='',
    ):
        super(SepLutNet, self).__init__()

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

        # Lut
        n_vertices_3d = 17
        n_vertices_1d = 17
        n_colors = 3
        n_ranks = 5
        lut1d_color_share = False
        self.lut3d_generator = LUT3DGenerator(
            n_colors, n_vertices_3d, bottom_dim, n_ranks)

        self.lut1d_generator = LUT1DGenerator(
            n_colors, n_vertices_1d, bottom_dim,
            color_share=lut1d_color_share)

        sparse_factor = 0.0001
        smooth_factor = 0
        monotonicity_factor = 0
        self.n_ranks = n_ranks
        self.n_colors = n_colors
        self.n_vertices_3d = n_vertices_3d
        self.n_vertices_1d = n_vertices_1d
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

    def color_trans(self, image, lut):

        out = lut_transform(image, lut)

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

        # generate 3x 1DLUTs and perform the 1D LUT transform
        lut1d = self.lut1d_generator(codes)  # (b, c, m)
        # achieved by converting the 1DLUTs into equivalent 3DLUT
        iluts = []
        for i in range(image.shape[0]):
            iluts.append(torch.stack(torch.meshgrid(*(lut1d[i].unbind(0)[::-1])), dim=0).flip(0))
        iluts = torch.stack(iluts, dim=0)  # (b, c, m, m, m)

        # generate 3DLUT and perform the 3D LUT transform
        lut3d_weights, lut3d = self.lut3d_generator(codes)  # (b, c, d, d, d)

        output_lowres = lut_transform(self.denormalize(image), iluts)
        output_lowres = self.color_trans(output_lowres, lut3d)

        attention_map = mask
        output_lowres = output_lowres * attention_map + image * (1 - attention_map)

        outputs = dict()
        outputs['images'] = output_lowres
        outputs['lut3d_weights'] = lut3d_weights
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
            output_fullres = lut_transform(self.denormalize(fr_img), iluts[id])  # [0, 1]
            output_fullres = self.color_trans(output_fullres, lut3d[id])
            output_fullres = output_fullres * fr_mask + fr_img * (1 - fr_mask)
            out_fr.append(output_fullres.squeeze())

        if len(out_fr) == 1:
            out_fr = out_fr[0]
        outputs['images_fullres'] = out_fr

        return outputs

