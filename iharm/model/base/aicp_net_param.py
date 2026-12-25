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
from poslut import poslut_transform
import matplotlib.pyplot as plt
from iharm.model.pct_functions import PCT



class AICP(nn.Module):

    def __init__(
            self,
            backbone_type='idih',
            input_normalization={'mean': [.485, .456, .406], 'std': [.229, .224, .225]},
            linear_num=9, clamp=True, color_space='RGB', use_attn=False,
            depth=4, norm_layer=nn.BatchNorm2d, batchnorm_from=0, attend_from=-1,
            image_fusion=False, ch=64, max_channels=512, attention_mid_k=2.0,
            backbone_from=-1, backbone_channels=None, backbone_mode='',
    ):
        super(AICP, self).__init__()

        self.linear_num = linear_num
        self.clamp = clamp
        self.color_space = color_space
        self.use_attn = use_attn

        self.mean = torch.tensor(input_normalization['mean'], dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(input_normalization['std'], dtype=torch.float32).view(1, 3, 1, 1)

        # self.PCT = PCT(transform_type='linear', dim=3, affine=True, color_space='RGB',
        #                mean=input_normalization['mean'], std=input_normalization['std'], clamp=clamp)
        # self.out_dim = self.PCT.get_out_dim() // 3
        self.out_dim = 4

        self.dims = 3 * self.linear_num * self.out_dim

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
            self.decoder = ViT_decoder(input_dim)

        self.inter_layer = nn.Conv2d(in_channels=input_dim, out_channels=(self.linear_num - 1) * 3, kernel_size=1)

        self.params_layer = nn.Conv2d(in_channels=input_dim, out_channels=self.dims, kernel_size=1)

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

    def get_coord(self, x):
        B, _, H, W = x.size()

        coordh, coordw = torch.meshgrid([torch.linspace(0, 1, H), torch.linspace(0, 1, W)])
        coordh = coordh.unsqueeze(0).unsqueeze(1).repeat(B, 1, 1, 1).to(x.device)
        coordw = coordw.unsqueeze(0).unsqueeze(1).repeat(B, 1, 1, 1).to(x.device)

        return coordw.detach(), coordh.detach()

    def get_vertices(self, intervals):
        B, _, _, H, W = intervals.shape   # [1, 3, 7, H, W]

        intervals = torch.cumsum(intervals, dim=2)   # [1, 3, 7, H, W]
        zeros = torch.zeros([B, 3, 1, H, W], device=intervals.device)
        vertices = torch.cat([zeros, intervals], dim=2)  # [1, 3, 8, H, W]

        return vertices    # [1, 3, 8, H, W]  range [0, 1]

    def affine_trans(self, images, params):

        # A: [B, H, W, 3, 3]， b: [B, H, W, 3]
        A = torch.stack([
            params[:, 0:3],  # a00, a01, a02
            params[:, 4:7],  # a10, a11, a12
            params[:, 8:11],  # a20, a21, a22
        ], dim=-1).permute(0, 2, 3, 1, 4)  # -> [B, H, W, 3, 3]

        b = torch.stack([
            params[:, 3],  # a03
            params[:, 7],  # a13
            params[:, 11],  # a23
        ], dim=1).permute(0, 2, 3, 1)  # -> [B, H, W, 3]

        images_vec = images.permute(0, 2, 3, 1).unsqueeze(-1)  # -> [B, H, W, 3, 1]

        # Y = A @ x + b
        out = torch.matmul(A, images_vec).squeeze(-1) + b  # -> [B, H, W, 3]
        out = out.permute(0, 3, 1, 2)  # [B, 3, H, W]

        return out


    def mapping(self, images, params, vertices):
        coordw, coordh = self.get_coord(images)

        x_list = list(torch.chunk(images.detach(), 3, dim=1))  # [[1, 1, 256, 256], [1, 1, 256, 256], [1, 1, 256, 256]]
        grid_list = [torch.cat([coordw, coordh, x_i], dim=1) for x_i in x_list]  # [[1, 3, 256, 256], [1, 3, 256, 256], [1, 3, 256, 256]]

        vertices_list = [vertices[:, i].permute(0, 2, 3, 1) for i in range(vertices.shape[1])]  # [[1, H, W， 8], [1, H, W， 8], [1, H, W， 8]]

        curve = torch.stack(torch.chunk(params, self.out_dim, dim=1), dim=1)  # [1, 1, 24, 256, 256]
        curve_list = list(torch.chunk(curve, 3, dim=2))  # [[1, 1, 8, 256, 256] , [1, 1, 8, 256, 256], [1, 1, 8, 256, 256]]

        out_params = torch.cat([poslut_transform(grid_i, curve_i, vertice_i) for grid_i, curve_i, vertice_i in zip(grid_list, curve_list, vertices_list)], dim=1)

        #out = self.PCT(image, out_params)
        out = self.affine_trans(images, out_params)

        if self.clamp:
            out = torch.clamp(out, 0, 1)
        out = self.normalize(out)

        return out

    def forward(self, image, image_fullres=None, mask=None, mask_fullres=None, backbone_features=None):

        # Low resolution branch
        x = torch.cat((image, mask), dim=1)

        intermediates = self.encoder(x, backbone_features)
        latent, attention_map = self.decoder(intermediates, image, mask)  # (N, 32, 256, 256), (N, 1, 256, 256)

        bottom_feat = intermediates[0]  # (N, 256, 32, 32)

        # intervals
        intervals = self.inter_layer(latent)  # [1, 7 * 3, H, W]
        B, _, H, W = intervals.shape
        intervals = intervals.reshape(B, 3, self.linear_num - 1, H, W)  # [1, 3, 7, H, W]
        intervals = torch.softmax(intervals, dim=2)  # [1, 3, 7, H, W]

        # vertices
        vertices = self.get_vertices(intervals)

        # param
        params = self.params_layer(latent)    # [1, 288, 256, 256]

        output_lowres = self.mapping(self.denormalize(image), params, vertices)  # input [0, 1]
        output_lowres = output_lowres * attention_map + image * (1 - attention_map)

        outputs = dict()
        outputs['intervals'] = intervals
        outputs['vertices'] = vertices
        outputs['images'] = output_lowres
        outputs['params'] = params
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
            output_fullres = self.mapping(self.denormalize(fr_img), params[id], vertices[id])  # [0, 1]
            output_fullres = output_fullres * fr_mask + fr_img * (1 - fr_mask)
            out_fr.append(output_fullres.squeeze())

        if len(out_fr) == 1:
            out_fr = out_fr[0]
        outputs['images_fullres'] = out_fr

        return outputs
