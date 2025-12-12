import matplotlib.pyplot as plt
import nibabel as nib
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
import numpy as np

from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from timm.models.registry import register_model
from timm.models.vision_transformer import _cfg

#from functools import partial
import functools

import math
import time
from nuscenes import NuScenes
from nuscenes.map_expansion.map_api import NuScenesMap
from nuscenes.map_expansion import arcline_path_utils
from nuscenes.map_expansion.bitmap import BitMap


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act1 = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
        self.act2 = act_layer()
    
    def forward(self, x, H, W, D):
        x = self.fc1(x)
        x = self.act1(x)
        x = self.dwconv(x, H, W, D)
        x = self.act2(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


        
class EfficientAttention(nn.Module):
    def __init__(self, dim, num_heads=2, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.q_conv = nn.Conv3d(dim, dim, kernel_size=1, stride=1, bias=qkv_bias)
        self.k_conv = nn.Conv3d(dim, dim, kernel_size=1, stride=1, bias=qkv_bias)
        self.v_conv = nn.Conv3d(dim, dim, kernel_size=1, stride=1, bias=qkv_bias)
        
        self.attn_drop = nn.Dropout(attn_drop)
        self.reprojection = nn.Conv3d(dim, dim, kernel_size=1)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, H, W, D):
        B, N, C = x.shape  
        
        x_3d = x.permute(0, 2, 1).reshape(B, C, H, W, D)
        orig_x = x
        
        q = self.q_conv(x_3d).reshape(B, self.num_heads, C//self.num_heads, H*W*D).permute(0,1,3,2)
        k = self.k_conv(x_3d).reshape(B, self.num_heads, C//self.num_heads, H*W*D).permute(0,1,3,2)
        v = self.v_conv(x_3d).reshape(B, self.num_heads, C//self.num_heads, H*W*D).permute(0,1,3,2)

        attended_values = []
        for i in range(self.num_heads):
            key = F.softmax(k[:, i, :, :], dim=2)
            query = F.softmax(q[:, i, :, :], dim=1)
            value = v[:, i, :, :]
            context = key @ value.transpose(-2, -1)
            attended_value = (
                context.transpose(-2, -1) @ query
            ).reshape(B, H, W, D, C // self.num_heads).permute(0, 4, 1, 2, 3)
            attended_values.append(attended_value)

        aggregated_values = torch.cat(attended_values, dim=1)
        reprojected_value = self.reprojection(aggregated_values)
        
        reprojected_value = reprojected_value.resize(B, N, C)
        #print("reprojected_value:", reprojected_value.shape)
        #print("orig_x:", orig_x.shape)
        attention = reprojected_value + orig_x
        
        return attention    
        

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=1,
                 linear=False):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.linear = linear
        self.sr_ratio = sr_ratio
        if not linear:
            if sr_ratio > 1:
                self.sr = nn.Conv3d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
                self.norm = nn.LayerNorm(dim)
        else:
            self.pool = nn.AdaptiveAvgPool3d(7)
            self.sr = nn.Conv3d(dim, dim, kernel_size=1, stride=1)
            self.norm = nn.LayerNorm(dim)
            self.act = nn.GELU()
    
    def forward(self, x, H, W, D):
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        if not self.linear:
            if self.sr_ratio > 1:
                x_ = x.permute(0, 2, 1).reshape(B, C, H, W, D)
                x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)
                x_ = self.norm(x_)
                kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            else:
                kv = self.kv(x).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        else:
            x_ = x.permute(0, 2, 1).reshape(B, C, H, W, D)
            x_ = self.sr(self.pool(x_)).reshape(B, C, -1).permute(0, 2, 1)
            x_ = self.norm(x_)
            x_ = self.act(x_)
            kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        #attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = (v @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        #x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = (attn @ q).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        

        return x


class Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, sr_ratio=1, linear=False):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            attn_drop=attn_drop, proj_drop=drop, sr_ratio=sr_ratio, linear=linear)
        #self.attn = EfficientAttention(
        #    dim,
        #    num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
        #    attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
    
    def forward(self, x, H, W, D):
        x = x + self.drop_path(self.attn(self.norm1(x), H, W, D))
        x = x + self.drop_path(self.mlp(self.norm2(x), H, W, D))

        return x


class DWConv(nn.Module):
    def __init__(self, dim=768):
        super(DWConv, self).__init__()
        self.dwconv = nn.Conv3d(dim, dim, 3, 1, 1, bias=False, groups=dim)
    
    def forward(self, x, H, W, D):
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W, D)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)

        return x


class OverlapPatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """

    def __init__(self, img_size=128, patch_size=7, stride=4, in_chans=3, embed_dim=768, flatten=True):
        super().__init__()
        img_size = (img_size, img_size, img_size)
        patch_size = (patch_size, patch_size, patch_size)

        self.img_size = img_size
        self.patch_size = patch_size
        self.H, self.W, self.D = img_size[0] // stride, img_size[1] // stride, img_size[2] // stride
        self.num_patches = self.H * self.W * self.D
        self.proj = nn.Conv3d(1024, 256, kernel_size=(3, 3, 3), stride=stride,
                              padding=(patch_size[0] // 2, patch_size[1] // 2, patch_size[2] // 2))
        # self.norm = nn.LayerNorm(embed_dim)
        self.flatten = flatten

        self.act = nn.GELU()
    
    def forward(self, x):
        x = self.proj(x)
        _, _, H, W, D = x.shape
        if self.flatten:
            # BCHW -> BNC
            x = x.flatten(2).transpose(1, 2)
        # x = self.norm(x)
        x = self.act(x)

        return x, H, W, D


# From "Conditional Positional Encodings for Vision Transformers" by Chu et al., 2021
# https://github.com/Meituan-AutoML/Twins/blob/fa2f80e62794eaa55e2c1fbb41679a718ff642d9/segmentation/gvt.py

class PosCNN(nn.Module):
    def __init__(self, in_chans, embed_dim=768, s=1, k=3):
        super(PosCNN, self).__init__()
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=k, stride=s, padding=k//2, bias=False, groups=embed_dim)
        self.s = s
    
    def forward(self, x, H, W, D):
        B, N, C = x.shape
        feat_token = x
        cnn_feat = feat_token.transpose(1, 2).view(B, C, H, W, D)
        if self.s == 1:
            x = self.proj(cnn_feat) + cnn_feat
        else:
            x = self.proj(cnn_feat)
        x = x.flatten(2).transpose(1, 2)
        return x


class C2F_ViT_stage(nn.Module):
    def __init__(self, img_size=128, patch_size=[3, 7, 15], stride=[2, 4, 8], num_classes=12, embed_dims=[256, 256, 256],
                 num_heads=[2, 2, 2], mlp_ratios=[2, 2, 2], qkv_bias=False, qk_scale=None, drop_rate=0.,
                 attn_drop_rate=0., norm_layer=nn.Identity, depths=[4, 4, 4], sr_ratios=[1, 1, 1], num_stages=3, linear=False):
        super().__init__()
        self.num_classes = num_classes
        self.depths = depths
        self.num_stages = num_stages

        for i in range(self.num_stages):
            patch_embed = OverlapPatchEmbed(img_size=img_size,
                                                  patch_size=patch_size[i],
                                                  stride=stride[i],
                                                  in_chans=2,
                                                  embed_dim=embed_dims[i])
            stage = nn.ModuleList([
                                         Block(dim=embed_dims[i], num_heads=num_heads[i], mlp_ratio=mlp_ratios[i],
                                               qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop_rate,
                                               attn_drop=attn_drop_rate, drop_path=0, norm_layer=norm_layer,
                                               sr_ratio=sr_ratios[i], linear=linear) for _ in range(depths[i])])

            head = nn.Sequential(
            nn.Linear(embed_dims[i], embed_dims[i] // 2, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims[i] // 2, num_classes, bias=False),
            nn.Tanh()
            )

            setattr(self, f"patch_embed_{i + 1}_xy", patch_embed)
            setattr(self, f"stage_{i + 1}", stage)
            setattr(self, f"head_{i+1}", head)

        for i in range(self.num_stages-1):
            squeeze = nn.Conv3d(embed_dims[i], embed_dims[i + 1], kernel_size=3, stride=1, padding=1)
            setattr(self, f"squeeze_{i + 1}", squeeze)

        self.avg_pool = nn.AvgPool3d(2, 2)
        self.affine_transform = AffineCOMTransform()

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv3d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.kernel_size[2] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def image_pyramid(self, x, level=3):
        out = [x]
        for i in range(level - 1):
            x = self.avg_pool(x)
            out.append(x)

        return out[::-1]

    def forward(self, x, y):
        B = x.shape[0]

        warpped_x_list = []
        affine_list = []

        x = self.image_pyramid(x, self.num_stages)
        y = self.image_pyramid(y, self.num_stages)

        for i in range(self.num_stages):
            if i == 0:
                xy = torch.cat([x[i], y[i]], dim=1)
            else:
                xy = torch.cat([warpped_x_list[i-1], y[i]], dim=1)

            patch_embed_xy = getattr(self, f"patch_embed_{i + 1}_xy")
            xy_patch_embed, H, W, D = patch_embed_xy(xy)

            if i > 0:
                xy_patch_embed = xy_patch_embed + xy_fea

            xy_fea = xy_patch_embed
            stage_block = getattr(self, f"stage_{i + 1}")
            for blk in stage_block:
                xy_fea = blk(xy_fea, H, W, D)

            head = getattr(self, f"head_{i + 1}")
            affine = head(xy_fea.mean(dim=1))
            affine_list.append(affine)

            if i < self.num_stages - 1:
                warpped_x, _ = self.affine_transform(x[i + 1], affine)
                warpped_x_list.append(warpped_x)

                xy_fea = xy_fea.reshape(B, H, W, D, -1).permute(0, 4, 1, 2, 3)
                squeeze = getattr(self, f"squeeze_{i + 1}")
                xy_fea = squeeze(xy_fea).flatten(2).transpose(1, 2)
            else:
                warpped_x, _ = self.affine_transform(x[i], affine)
                warpped_x_list.append(warpped_x)

        return warpped_x_list, y, affine_list


class DecoupledHead(nn.Module):
    def __init__(self, embed_dim, num_classes):
        super().__init__()
        self.trans_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2, bias=False), 
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim // 2, num_classes, bias=False),
            nn.Tanh())
        self.rot_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim // 2, num_classes, bias=False),
            nn.Tanh()) 
        self.scale_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim // 2, num_classes, bias=False),
            nn.Sigmoid()) 

    def forward(self, x):
        trans = self.trans_head(x) 
        rot = self.rot_head(x) * math.pi
        scale = self.scale_head(x) + 0.5
        return torch.cat([trans, rot, scale], dim=-1)
        

        

class C2F_ViT_stage_pos(nn.Module):
    def __init__(self, img_size=128, patch_size=[3, 7, 15], stride=[2, 4, 8], num_classes=12, embed_dims=[256, 256, 256],
                 num_heads=[2, 2, 2], mlp_ratios=[2, 2, 2], qkv_bias=False, qk_scale=None, drop_rate=0.,
                 attn_drop_rate=0., norm_layer=nn.Identity, depths=[4, 4, 4], sr_ratios=[1, 1, 1], num_stages=3, linear=False):
        super().__init__()
        self.num_classes = num_classes
        self.depths = depths
        self.num_stages = num_stages

        for i in range(self.num_stages):
            patch_embed = OverlapPatchEmbed(img_size=img_size,
                                                  patch_size=patch_size[i],
                                                  stride=stride[i],
                                                  in_chans=2,
                                                  embed_dim=embed_dims[i])
            stage = nn.ModuleList([
                                         Block(dim=embed_dims[i], num_heads=num_heads[i], mlp_ratio=mlp_ratios[i],
                                               qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop_rate,
                                               attn_drop=attn_drop_rate, drop_path=0, norm_layer=norm_layer,
                                               sr_ratio=sr_ratios[i], linear=linear) for _ in range(depths[i])])

            #head = nn.Sequential(
            #nn.Linear(embed_dims[i], embed_dims[i] // 2, bias=False),
            #nn.ReLU(inplace=True),
            #nn.Linear(embed_dims[i] // 2, num_classes, bias=False),
            #nn.Tanh()
            #)
            head = DecoupledHead(embed_dim = embed_dims[i], num_classes = self.num_classes)

            i_imgsize = img_size//(2**(num_stages-1-i))
            pos_embed = nn.Parameter(torch.zeros(1, (i_imgsize//stride[i]) ** 3, embed_dims[i]))
            trunc_normal_(pos_embed, std=0.02)

            setattr(self, f"patch_embed_{i + 1}_xy", patch_embed)
            setattr(self, f"stage_{i + 1}", stage)
            setattr(self, f"head_{i + 1}", head)
            setattr(self, f"pos_embed_{i + 1}", pos_embed)

        for i in range(self.num_stages-1):
            squeeze = nn.Conv3d(embed_dims[i], embed_dims[i + 1], kernel_size=3, stride=1, padding=1)
            setattr(self, f"squeeze_{i + 1}", squeeze)

        self.avg_pool = nn.AvgPool3d(2, 2)
        self.affine_transform = AffineCOMTransform()

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv3d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.kernel_size[2] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def image_pyramid(self, x, level=3):
        out = [x]
        
        for i in range(level - 1):
            x = self.avg_pool(x)
            #x = x.permute(0, 2, 1, 3, 4)
            out.append(x)

        return out[::-1]
    
    def forward(self, x, y):
        B = x.shape[0]

        warpped_x_list = []
        affine_list = []
        x = self.image_pyramid(x, self.num_stages)
        y = self.image_pyramid(y, self.num_stages)
        
        for i in range(self.num_stages):
            if i == 0:
                xy = torch.cat([x[i], y[i]], dim=1)
            else:
                xy = torch.cat([warpped_x_list[i-1], y[i]], dim=1)

            patch_embed_xy = getattr(self, f"patch_embed_{i + 1}_xy")
            xy_patch_embed, H, W, D = patch_embed_xy(xy)

            # position embedding
            pos_embed = getattr(self, f"pos_embed_{i + 1}")
            #print(f"xy_patch_embed shape: {xy_patch_embed.shape}")
            #print(f"pos_embed shape: {pos_embed.shape}")
            #xy_patch_embed = xy_patch_embed + pos_embed
            
            xy_patch_embed = xy_patch_embed + pos_embed[:, :xy_patch_embed.shape[1]]
            

            if i > 0:
                xy_patch_embed = xy_patch_embed + xy_fea

            xy_fea = xy_patch_embed
            stage_block = getattr(self, f"stage_{i + 1}")
            for blk in stage_block:
                xy_fea = blk(xy_fea, H, W, D)

            head = getattr(self, f"head_{i+1}")
            affine = head(xy_fea.mean(dim=1))
            #print("affine: ", affine)
            affine_list.append(affine)

            if i < self.num_stages - 1:
                warpped_x, _ = self.affine_transform(x[i + 1], affine)
                warpped_x_list.append(warpped_x)

                xy_fea = xy_fea.reshape(B, H, W, D, -1).permute(0, 4, 1, 2, 3)
                squeeze = getattr(self, f"squeeze_{i + 1}")
                xy_fea = squeeze(xy_fea).flatten(2).transpose(1, 2)
            else:
                warpped_x, _ = self.affine_transform(x[i], affine)
                warpped_x_list.append(warpped_x)
        
        #del x, xy, warpped_x, xy_patch_embed, xy_fea
        #torch.cuda.empty_cache()

        return warpped_x_list, y, affine_list


class C2F_ViT_stage_peg(nn.Module):
    def __init__(self, img_size=128, patch_size=[3, 7, 15], stride=[2, 4, 8], num_classes=12, embed_dims=[256, 256, 256],
                 num_heads=[2, 2, 2], mlp_ratios=[2, 2, 2], qkv_bias=False, qk_scale=None, drop_rate=0.,
                 attn_drop_rate=0., norm_layer=nn.Identity, depths=[4, 4, 4], sr_ratios=[1, 1, 1], num_stages=3, linear=False):
        super().__init__()
        self.num_classes = num_classes
        self.depths = depths
        self.num_stages = num_stages

        for i in range(self.num_stages):
            patch_embed = OverlapPatchEmbed(img_size=img_size,
                                                  patch_size=patch_size[i],
                                                  stride=stride[i],
                                                  in_chans=2,
                                                  embed_dim=embed_dims[i])
            stage = nn.ModuleList([
                                         Block(dim=embed_dims[i], num_heads=num_heads[i], mlp_ratio=mlp_ratios[i],
                                               qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop_rate,
                                               attn_drop=attn_drop_rate, drop_path=0, norm_layer=norm_layer,
                                               sr_ratio=sr_ratios[i], linear=linear) for _ in range(depths[i])])

            head = nn.Sequential(
            nn.Linear(embed_dims[i], embed_dims[i] // 2, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims[i] // 2, num_classes, bias=False),
            nn.Tanh()
            )

            pos_cnn = PosCNN(embed_dims[i], embed_dims[i], k=patch_size[i])

            setattr(self, f"patch_embed_{i + 1}_xy", patch_embed)
            setattr(self, f"stage_{i + 1}", stage)
            setattr(self, f"head_{i + 1}", head)
            setattr(self, f"pos_cnn_{i + 1}", pos_cnn)

        for i in range(self.num_stages-1):
            squeeze = nn.Conv3d(embed_dims[i], embed_dims[i + 1], kernel_size=3, stride=1, padding=1)
            setattr(self, f"squeeze_{i + 1}", squeeze)

        self.avg_pool = nn.AvgPool3d(2, 2)
        self.affine_transform = AffineCOMTransform()

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv3d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.kernel_size[2] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def image_pyramid(self, x, level=3):
        out = [x]
        for i in range(level - 1):
            x = self.avg_pool(x)
            out.append(x)

        return out[::-1]

    def forward(self, x, y):
        B = x.shape[0]

        warpped_x_list = []
        affine_list = []

        x = self.image_pyramid(x, self.num_stages)
        y = self.image_pyramid(y, self.num_stages)

        for i in range(self.num_stages):
            if i == 0:
                xy = torch.cat([x[i], y[i]], dim=1)
            else:
                xy = torch.cat([warpped_x_list[i - 1], y[i]], dim=1)

            patch_embed_xy = getattr(self, f"patch_embed_{i + 1}_xy")
            xy_patch_embed, H, W, D = patch_embed_xy(xy)

            if i > 0:
                xy_patch_embed = xy_patch_embed + xy_fea

            xy_fea = xy_patch_embed
            stage_block = getattr(self, f"stage_{i + 1}")
            for index, blk in enumerate(stage_block):
                xy_fea = blk(xy_fea, H, W, D)
                if index == 0:
                    pos_cnn = getattr(self, f"pos_cnn_{i + 1}")
                    xy_fea = pos_cnn(xy_fea, H, W, D)

            head = getattr(self, f"head_{i+1}")
            affine = head(xy_fea.mean(dim=1))
            affine_list.append(affine)

            if i < self.num_stages - 1:
                warpped_x, _ = self.affine_transform(x[i + 1], affine)
                warpped_x_list.append(warpped_x)

                xy_fea = xy_fea.reshape(B, H, W, D, -1).permute(0, 4, 1, 2, 3)
                squeeze = getattr(self, f"squeeze_{i + 1}")
                xy_fea = squeeze(xy_fea).flatten(2).transpose(1, 2)
            else:
                warpped_x, _ = self.affine_transform(x[i], affine)
                warpped_x_list.append(warpped_x)

        return warpped_x_list, y, affine_list


class AffineCOMTransform(nn.Module):
    def __init__(self, use_com=True):
        super(AffineCOMTransform, self).__init__()

        self.translation_m = None
        self.rotation_x = None
        self.rotation_y = None
        self.rotation_z = None
        self.rotation_m = None
        self.shearing_m = None
        self.scaling_m = None

        self.id = torch.zeros((1, 3, 4)).cuda()
        self.id[0, 0, 0] = 1
        self.id[0, 1, 1] = 1
        self.id[0, 2, 2] = 1

        self.use_com = use_com
    
    def forward(self, x, affine_para):
        # Matrix that register x to its center of mass
        #affine_matrix_2d = self.id.repeat(x.shape[0], 1, 1)
        #id_grid = F.affine_grid(affine_matrix_2d, x.shape, align_corners=True) 
        id_grid = F.affine_grid(self.id, x.shape, align_corners=True)

        to_center_matrix = torch.eye(4).cuda()
        reversed_to_center_matrix = torch.eye(4).cuda()
        #batch_size = x.shape[0]
        #to_center_matrix = torch.eye(4).cuda()
        #to_center_matrix[0, 0, 0] = 1
        #to_center_matrix[0, 1, 1] = 1
        #to_center_matrix[0, 2, 2] = 1

        #self.scaling_m = torch.zeros(3, 3).cuda()
        if self.use_com:
            x_sum = torch.sum(x)
            center_mass_x = torch.sum(x.permute(0, 2, 3, 4, 1)[..., 0] * id_grid[..., 0]) / x_sum
            center_mass_y = torch.sum(x.permute(0, 2, 3, 4, 1)[..., 0] * id_grid[..., 1]) / x_sum
            center_mass_z = torch.sum(x.permute(0, 2, 3, 4, 1)[..., 0] * id_grid[..., 2]) / x_sum

            to_center_matrix[0, 3] = center_mass_x
            to_center_matrix[1, 3] = center_mass_y
            to_center_matrix[2, 3] = center_mass_z
            reversed_to_center_matrix[0, 3] = -center_mass_x
            reversed_to_center_matrix[1, 3] = -center_mass_y
            reversed_to_center_matrix[2, 3] = -center_mass_z
            #print("to_center_matrixshape: ", to_center_matrix.shape)
            #to_center_matrix[0, 2] = center_mass_x
            #to_center_matrix[1, 2] = center_mass_y
            #reversed_to_center_matrix[0, 2] = -center_mass_x
            #reversed_to_center_matrix[1, 2] = -center_mass_y

        self.translation_m = torch.eye(4).cuda()
        self.rotation_x = torch.eye(4).cuda()
        self.rotation_y = torch.eye(4).cuda()
        self.rotation_z = torch.eye(4).cuda()
        self.rotation_m = torch.eye(4).cuda()
        self.shearing_m = torch.eye(4).cuda()
        self.scaling_m = torch.eye(4).cuda()
        #print("affine_para:", affine_para)

        #trans_xyz = affine_para[0, 0:2]
        #rotate_xyz = affine_para[1, 0:2] * math.pi
        #shearing_xyz = affine_para[2, 0:2] * math.pi
        #scaling_xyz = 1 + (affine_para[3, 0:2] * 0.5)
        trans_xyz = affine_para[0, 0:3]
        rotate_xyz = affine_para[0, 3:6] * math.pi
        shearing_xyz = affine_para[0, 6:9] * math.pi
        scaling_xyz = 1 + (affine_para[0, 9:12] * 0.5)
        
        #print("11111111111shape: ", trans_xyz, rotate_xyz, shearing_xyz, scaling_xyz)

        self.translation_m[0, 3] = trans_xyz[0]
        self.translation_m[1, 3] = trans_xyz[1]
        self.translation_m[2, 3] = trans_xyz[2]
        #print("scaling_m: ", self.scaling_m.shape)
        #print("shearing_xyz: ", scaling_xyz, shearing_xyz.shape)
        self.scaling_m[0, 0] = scaling_xyz[0]
        self.scaling_m[1, 1] = scaling_xyz[1]
        self.scaling_m[2, 2] = scaling_xyz[2]

        self.rotation_x[1, 1] = torch.cos(rotate_xyz[0])
        self.rotation_x[1, 2] = -torch.sin(rotate_xyz[0])
        self.rotation_x[2, 1] = torch.sin(rotate_xyz[0])
        self.rotation_x[2, 2] = torch.cos(rotate_xyz[0])

        self.rotation_y[0, 0] = torch.cos(rotate_xyz[1])
        self.rotation_y[0, 2] = torch.sin(rotate_xyz[1])
        self.rotation_y[2, 0] = -torch.sin(rotate_xyz[1])
        self.rotation_y[2, 2] = torch.cos(rotate_xyz[1])

        self.rotation_z[0, 0] = torch.cos(rotate_xyz[2])
        self.rotation_z[0, 1] = -torch.sin(rotate_xyz[2])
        self.rotation_z[1, 0] = torch.sin(rotate_xyz[2])
        self.rotation_z[1, 1] = torch.cos(rotate_xyz[2])

        self.rotation_m = torch.mm(torch.mm(self.rotation_z, self.rotation_y), self.rotation_x)

        self.shearing_m[0, 1] = shearing_xyz[0]
        self.shearing_m[0, 2] = shearing_xyz[1]
        self.shearing_m[1, 2] = shearing_xyz[2]
        #print("all: ", to_center_matrix, self.shearing_m, self.scaling_m, self.rotation_m, reversed_to_center_matrix, self.translation_m)
        output_affine_m = torch.mm(to_center_matrix, torch.mm(self.shearing_m, torch.mm(self.scaling_m,
                                                                                        torch.mm(self.rotation_m,
                                                                                                 torch.mm(
                                                                                                     reversed_to_center_matrix,
                                                                                                     self.translation_m)))))
        #batch_size = x.shape[0]
        #affine_matrix = output_affine_m[0:3].unsqueeze(0).repeat(batch_size, 1, 1)
        grid = F.affine_grid(output_affine_m[0:3].unsqueeze(0), x.shape, align_corners=True)
        transformed_x = F.grid_sample(x, grid, mode='bilinear', align_corners=True)
        
        #del affine_matrix
        #torch.cuda.empty_cache()

        return transformed_x, output_affine_m[0:3].unsqueeze(0)


class DirectAffineTransform(nn.Module):
    def __init__(self):
        super(DirectAffineTransform, self).__init__()

        self.id = torch.zeros((1, 3, 4)).cuda()
        self.id[0, 0, 0] = 1
        self.id[0, 1, 1] = 1
        self.id[0, 2, 2] = 1

    def forward(self, x, affine_para):
        affine_matrix = affine_para.reshape(1, 3, 4) + self.id

        grid = F.affine_grid(affine_matrix, x.shape, align_corners=True)
        transformed_x = F.grid_sample(x, grid, mode='bilinear', align_corners=True)

        return transformed_x, affine_matrix


class Center_of_mass_initial_pairwise(nn.Module):
    def __init__(self):
        super(Center_of_mass_initial_pairwise, self).__init__()
        self.id = torch.zeros((1, 3, 4)).cuda()
        self.id[0, 0, 0] = 1
        self.id[0, 1, 1] = 1
        self.id[0, 2, 2] = 1

        self.to_center_matrix = torch.zeros((1, 3, 4)).cuda()
        self.to_center_matrix[0, 0, 0] = 1
        self.to_center_matrix[0, 1, 1] = 1
        self.to_center_matrix[0, 2, 2] = 1
    
    def forward(self, x, y):
        # center of mass of x -> center of mass of y
        affine_matrix_2d = self.id[:, :2, :]
        affine_matrix_2d = affine_matrix_2d[:, :, :3]
        B = x.shape[0]
        affine_matrix_2d = affine_matrix_2d.repeat(B, 1, 1)
        #print("dim0:", affine_matrix_2d.shape, x.shape)
        id_grid = F.affine_grid(affine_matrix_2d, x.shape, align_corners=True)
        # mask = (x > 0).float()
        # mask_sum = torch.sum(mask)
        x_sum = torch.sum(x)
        #print("xshape:", x.shape)
        #print("idshape:", id_grid.shape)
        x_center_mass_x = torch.sum(x.permute(0, 2, 3, 1)[..., 0] * id_grid[..., 0])/x_sum
        x_center_mass_y = torch.sum(x.permute(0, 2, 3, 1)[..., 0] * id_grid[..., 1])/x_sum
        #x_center_mass_z = torch.sum(x.permute(0, 2, 3, 1)[..., 0] * id_grid[..., 2])/x_sum

        y_sum = torch.sum(y)
        y_center_mass_x = torch.sum(y.permute(0, 2, 3, 1)[..., 0] * id_grid[..., 0]) / y_sum
        y_center_mass_y = torch.sum(y.permute(0, 2, 3, 1)[..., 0] * id_grid[..., 1]) / y_sum
        #y_center_mass_z = torch.sum(y.permute(0, 2, 3, 4, 1)[..., 0] * id_grid[..., 2]) / y_sum

        self.to_center_matrix[0, 0, 3] = x_center_mass_x - y_center_mass_x
        self.to_center_matrix[0, 1, 3] = x_center_mass_y - y_center_mass_y
        #self.to_center_matrix[0, 2, 3] = x_center_mass_z - y_center_mass_z
        
        to_center_matrix = self.to_center_matrix[:, :2, :]  # Extract the first two rows (2x3) for affine transformation
        to_center_matrix = to_center_matrix[:, :, :3]  # Ensure the shape is Nx2x3
        B = y.shape[0]
        to_center_matrix = to_center_matrix.repeat(B, 1, 1)
        grid = F.affine_grid(to_center_matrix, x.shape, align_corners=True)
        transformed_image = F.grid_sample(x, grid, align_corners=True)

        # print(affine_para)
        # print(output_affine_m[0:3])

        return transformed_image, grid


class NCC(torch.nn.Module):
    """
    local (over window) normalized cross correlation
    """
    def __init__(self, win=5, eps=1e-5):
        super(NCC, self).__init__()
        self.win = win
        self.eps = eps
        self.w_temp = win

    def forward(self, I, J):
        ndims = 3
        win_size_1d = self.w_temp
        channels = I.size(1)
        #I = I.permute(1, 0, 2, 3, 4)
        #J = J.permute(1, 0, 2, 3, 4)
        #print("Ishape: ", I.shape)
        #print("Jshape: ", J.shape)

        # set window size
        if self.win is None:
            self.win = [5] * ndims
        else:
            self.win = [self.w_temp] * ndims

        weight_win_size = self.w_temp
        #weight = torch.ones((1, 1, weight_win_size, weight_win_size, weight_win_size), device=I.device, requires_grad=False)
        weight = torch.ones((channels, 1, weight_win_size, weight_win_size, weight_win_size), device=I.device, requires_grad=False)
        #weight = torch.ones(
        #    (1, 1, channels, win_size_1d, win_size_1d),
        #    device=I.device,
        #    requires_grad=False
        #)
        weight = weight / torch.numel(weight[0, 0, ...])
        #conv_fn = F.conv3d
        conv_fn = functools.partial(F.conv3d, groups=channels)

        # compute CC squares
        #I2 = I*I
        #J2 = J*J
        #IJ = I*J
        #print("I2:", I2.shape)
        #print("J2:", J2.shape)
        #print("IJ:", IJ.shape)
        # compute filters
        # compute local sums via convolution
        #, groups=channels
        I_sum = conv_fn(I, weight, padding=int(win_size_1d/2))
        J_sum = conv_fn(J, weight, padding=int(win_size_1d/2))
        I2_sum = conv_fn(I*I, weight, padding=int(win_size_1d/2))
        J2_sum = conv_fn(J*J, weight, padding=int(win_size_1d/2))
        IJ_sum = conv_fn(I*J, weight, padding=int(win_size_1d/2))

        # compute cross correltorch.
        #win_size = win_size_1d**ndims
        #u_I = I_sum/win_size
        #u_J = J_sum/win_size

        cross = IJ_sum - (J_sum/(win_size_1d**ndims))*I_sum - (I_sum/(win_size_1d**ndims))*J_sum + (I_sum/(win_size_1d**ndims))*(J_sum/(win_size_1d**ndims))*(win_size_1d**ndims)
        I_var = I2_sum - 2 * (I_sum/(win_size_1d**ndims)) * I_sum + (I_sum/(win_size_1d**ndims))*(I_sum/(win_size_1d**ndims))*(win_size_1d**ndims)
        J_var = J2_sum - 2 * (J_sum/(win_size_1d**ndims)) * J_sum + (J_sum/(win_size_1d**ndims))*(J_sum/(win_size_1d**ndims))*(win_size_1d**ndims)

        cc = cross * cross / (I_var * J_var + self.eps)
        
        del I_sum, J_sum, I2_sum, J2_sum, IJ_sum, cross, I_var, J_var
        torch.cuda.empty_cache()

        # return negative cc.
        return -1.0 * torch.mean(cc)


class multi_resolution_NCC(torch.nn.Module):
    """
    local (over window) normalized cross correlation
    """
    def  __init__(self, win=None, eps=1e-5, scale=3, kernel=1, compress_ratio=0.5):
        super(multi_resolution_NCC, self).__init__()
        self.num_scale = scale
        self.kernel = kernel
        self.similarity_metric = []
        #self.channel_compress = nn.Conv3d(
        #    in_channels=3,
        #    out_channels=int(3*compress_ratio), 
        #    kernel_size=1
        #)

        for i in range(scale):
            self.similarity_metric.append(NCC(win=win - (i*2)))
            # self.similarity_metric.append(Normalized_Gradient_Field(eps=0.01))
    
    def forward(self, I, J):
        total_NCC = []
        current_I, current_J = I, J
        for i in range(self.num_scale):
            current_NCC = self.similarity_metric[i](I, J)
            total_NCC.append(current_NCC/(2**i))
            # print(scale_I.size(), scale_J.size())
            del current_NCC
            torch.cuda.empty_cache()
            
            #I = I.repeat(1, 1, 3, 1, 1)
            #J = J.repeat(1, 1, 3, 1, 1)
            #I = self.channel_compress(I)
            #J = self.channel_compress(J)
            
            current_I = nn.functional.avg_pool3d(current_I, kernel_size=self.kernel, stride=2, padding=self.kernel//2, count_include_pad=False)
            current_J = nn.functional.avg_pool3d(current_J, kernel_size=self.kernel, stride=2, padding=self.kernel//2, count_include_pad=False)

        return sum(total_NCC)


class DiceLoss(nn.Module):
    def __init__(self):
        super(DiceLoss, self).__init__()
        self.eps = 1e-5

    def forward(self, input, target):
        N = target.size(0)

        input_flat = input.view(N, -1)
        target_flat = target.view(N, -1)

        intersection = input_flat * target_flat

        loss = 2. * (intersection.sum(1) + self.eps) / (input_flat.sum(1) + target_flat.sum(1) + self.eps)
        loss = 1. - loss.sum() / N

        return loss


class MulticlassDiceLossVectorize(nn.Module):
    """
    requires one hot encoded target. Applies DiceLoss on each class iteratively.
    requires input.shape[0:1] and target.shape[0:1] to be (N, C) where N is
      batch size and C is number of classes
    """
    def __init__(self):
        super(MulticlassDiceLossVectorize, self).__init__()
        self.Diceloss = DiceLoss()
        self.eps = 1e-5

    def forward(self, input, target):
        N, C, H, W, D = input.shape
        input_flat = input.view(N, C, -1)
        target_flat = target.view(N, C, -1)

        intersection = input_flat * target_flat
        loss = 2. * (torch.sum(intersection, dim=-1) + self.eps) / (torch.sum(input_flat, dim=-1) + torch.sum(target_flat, dim=-1) + self.eps)
        loss = 1. - torch.mean(loss, dim=-1)

        return torch.mean(loss)


data_root = "/media/ubuntu/KESU/C2FViT-main/data/nuscenes/"
nusc = NuScenes(version='v1.0-mini', dataroot=data_root, verbose=True) 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
def prepare_map(car_pose, map_name, maps, full_extents, scales, radius=100):#, nusc_map=None, bitmap=None):
    #print(nusc_map,bitmap)
    #if nusc_map is None or bitmap is None:
    #    nusc_map = NuScenesMap(dataroot="/data/yali_data/C2FViT-main/data/nuscenes/", map_name=map_name)
    #    bitmap = BitMap(nusc_map.dataroot, nusc_map.map_name, 'basemap')
    
    color_to_index = {
        (166, 206, 227): 1,  
        (31, 120, 180): 2,   
        (178, 223, 138): 3,  
        (51, 160, 44): 4,    
        (251, 154, 153): 5,  
        (227, 26, 28): 6,   
        (253, 191, 111): 7,  
        (255, 127, 0): 8,    
        (202, 178, 214): 9,  
        (106, 61, 154): 10,  
        (126, 119, 46): 11   
    }
    colors = np.array(list(color_to_index.keys()), dtype=np.uint8)
    color_indices = np.array(list(color_to_index.values()), dtype=np.int64)
    full_map = maps[map_name]
    full_extent = full_extents[map_name]
    scale = scales[map_name]
    x_min, y_min, x_max, y_max = full_extent
    
    
    car_x, car_y = car_pose[0], car_pose[1]
    car_x, car_y = int(car_x * scale), int(car_y * scale)
    h, w, _ = full_map.shape
    x0 = car_x - radius
    x1 = car_x + radius
    y0 = car_y - radius
    y1 = car_y + radius
    layers = ['drivable_area', 'road_segment', 'road_block', 'lane', 'ped_crossing', 'walkway', 'stop_line', 'carpark_area', 'road_divider', 'lane_divider', 'traffic_light']
    map_layer_indices = []
    #map_tensors = []
    my_patch = full_map[y0:y1, x0:x1, :]
    #plt.imshow(my_patch, cmap="jet")
    #plt.title("Map Feature Map")
    #plt.show()
    #(car_x - radius, car_y - radius, car_x + radius, car_y + radius)
    #fig, ax = nusc_map.render_map_patch(my_patch, nusc_map.non_geometric_layers, figsize=(10, 10), bitmap=bitmap)
    #fig.canvas.draw()


    #img_buffer = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)

    #width, height = fig.canvas.get_width_height()
    #img = img_buffer.reshape(height, width, 3)
    #class_index_map = fast_color_match(img, colors, color_indices)
    #map_layer_indices.append(class_index_map)
    for layername in layers:
        #fig, ax = nusc_map.render_map_patch(
        #    my_patch,
        #    [layername],  
        #    figsize=(10, 10),
        #    bitmap=bitmap
        #)
        
        #fig.canvas.draw()
        #img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        #img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        #img_buffer = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        #width_canvas, height_canvas = fig.canvas.get_width_height()
   #     plt.close(fig)
        #img = img.reshape(height_canvas, width_canvas, 3)

        #class_index_map = np.zeros((height_canvas, width_canvas), dtype=np.int64)
        class_index_map = fast_color_match(my_patch, colors, color_indices)
        
    #    class_index_map = fast_color_match(img, colors, color_indices)
        map_layer_indices.append(class_index_map)
    #for color, idx in color_to_index.items():
    #    color_normalized = np.array(color) / 255.0
    #    matches = np.isclose(img[:, :, :3] / 255.0, color_normalized).all(axis=-1)
        #        #matches = distance < 0.
    #    class_index_map[matches] = idx
        #        plt.close(fig)
    
    #map_layer_indices.append(class_index_map) 
    #plt.close(fig)
    img = np.stack(map_layer_indices, axis=0)
    
    return img 

    
    #fig, ax = nusc_map.render_map_patch(my_patch, nusc_map.non_geometric_layers, figsize=(10, 10), bitmap=bitmap)
    #fig.canvas.draw()
    #width, height = fig.canvas.get_width_height()
    #img_buffer = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    #img_array = img_buffer.reshape(3, height, width)
    #img_array = img_array.astype(np.float32) / 255.0
    #return img_array
    
def fast_color_match(img, colors, color_indices, threshold=0.1):
    img = img[:, :, :3]
    

    diff = img.reshape(-1, 1, 3) - colors.reshape(1, -1, 3) 
    squared_dist = np.sum(diff**2, axis=2)                  
    
  
    min_indices = np.argmin(squared_dist, axis=1)          
    min_distances = np.min(squared_dist, axis=1)            
    
 
    valid_mask = min_distances < (threshold**2 * 3 * 255**2) 
    class_index_map = np.zeros_like(min_indices, dtype=np.int64)
    class_index_map[valid_mask] = color_indices[min_indices[valid_mask]]
    
    return class_index_map.reshape(img.shape[:2]) 
    
    
def get_pose(nusc, sample_token):
        # sd_record = nusc.get('sample_data', sample_token)
        # matched_data = next((item for item in sample_data_list if item.get("sample_token") == target_sample_token), None)
        sd_record = None
        for record in nusc.sample_data:
            if record["sample_token"] == sample_token:
                sd_record = record
        # print("1111111111111", sd_record)
        pose_token = sd_record['ego_pose_token']

        pose_record = nusc.get('ego_pose', pose_token)
        translation = pose_record['translation'] 
        rotation = pose_record['rotation'] 
        #rotation = pose_record['rotation'] 
        #print("000000004translation", translation)
        #print("000000003rotation", rotation)

        return translation, rotation   
        
def get_location(nusc, sample_token):
        sample_record = nusc.get('sample', sample_token)
        scene_token = sample_record['scene_token']

    
        scene_record = nusc.get('scene', scene_token)
        log_token = scene_record['log_token']

    
        log_record = nusc.get('log', log_token)
        location = log_record['location']

        return location    
        
        
def generate_gt_masks_bev(nusc, map_name, car_pos, data_root, full_extents, canvas_size=(128, 128),
                          layer_names=['drivable_area', 'walkway'],
                          patch_angle=0,
                          patch_box_size=(128, 128)):
    nusc_map = NuScenesMap(dataroot=data_root, map_name=map_name)
    x_min, y_min, _, _ = full_extents[map_name]
    x, y, _ = car_pos
    pixel_x = x - x_min
    pixel_y = y - y_min
    width, height = patch_box_size
    patch_box = (x, y, width, height)
    mask = nusc_map.get_map_mask(patch_box, patch_angle, layer_names, canvas_size)
    mask = mask[0].astype(np.float32)
    gt_masks_bev = torch.tensor(mask).unsqueeze(0).unsqueeze(0)
    return gt_masks_bev
        
        
class CombinedModel(nn.Module):
    def __init__(self, bevfusion, map_encoder, model, num_seg_classes=1):
        super(CombinedModel, self).__init__()
        self.bevfusion = bevfusion
        self.map_encoder = map_encoder
        self.model = model
        self.bev_seg_head = nn.Conv2d(512, num_seg_classes, kernel_size=1)
        self.map_seg_head = nn.Conv2d(512, num_seg_classes, kernel_size=1)
        #self.norm_bev = nn.BatchNorm2d(512)
        #self.norm_map = nn.BatchNorm2d(512)
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.lambda_bev = 0.5
        self.lambda_map = 0.5
    def forward(self, img, points, camera2ego, lidar2ego, lidar2camera, lidar2image, camera_intrinsics, camera2lidar,
                img_aug_matrix, lidar_aug_matrix, metas, depths, com_initial, maps, full_extents, scales, radar=None, gt_masks_bev=None, gt_bboxes_3d=None, gt_labels_3d=None):
        
        #start_time = time.time()
        f_bev = self.bevfusion(img=img, points=points, camera2ego=camera2ego, lidar2ego=lidar2ego, lidar2camera=lidar2camera, lidar2image=lidar2image, camera_intrinsics=camera_intrinsics, camera2lidar=camera2lidar, img_aug_matrix=img_aug_matrix, lidar_aug_matrix=lidar_aug_matrix, metas=metas, depths=depths, radar=radar, gt_masks_bev=gt_masks_bev, gt_bboxes_3d=gt_bboxes_3d, gt_labels_3d=gt_labels_3d)
        #print("bev finish: ", f_bev[0])
        #print(f"bevfusion time: {time.time() - start_time:.2f} seconds")
        #canvas = f_bev.copy()
        #canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
        #canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
            
            
        #plt.imshow(f_bev[0][0].mean(dim=0).cpu().detach().numpy(), cmap="jet")
        #plt.title("BEV Feature Map")
        #plt.show()
        #start_time = time.time()
        sample_token = metas[0]["token"]
        map_name = get_location(nusc, sample_token)
        #print("map_name:", map_name)
        car_pos, _ = get_pose(nusc, sample_token)
        gt_masks_bev = generate_gt_masks_bev(nusc, map_name, car_pos, data_root, full_extents).to(device)
        gt_masks_map = generate_gt_masks_bev(nusc, map_name, car_pos, data_root, full_extents, canvas_size=(512, 512), patch_box_size=(512, 512)).to(device)
        gt_masks_map_down = F.interpolate(gt_masks_map.float(), size=(128, 128), mode='nearest')
        #plt.imshow(gt_masks_bev[0, 0].cpu().numpy(), cmap="gray")
        #plt.title("GT Mask")
        #plt.show()
        #nusc_map = NuScenesMap(dataroot="/data/yali_data/C2FViT-main/data/nuscenes/", map_name=map_name)
        #bitmap = BitMap(nusc_map.dataroot, nusc_map.map_name, 'basemap')
        map_img  = prepare_map(car_pos, map_name, maps=maps, full_extents=full_extents, scales=scales, radius=256)#, nusc_map=nusc_map, bitmap=bitmap)
        #map_img = render_by_coordinates(car_pos, map_name, sample_token=sample_token, radius=100)
        #print(f"map_encoder time: {time.time() - start_time:.2f} seconds!")
            
            
            
        map_img_tensor = torch.from_numpy(map_img).permute(2, 0, 1).unsqueeze(0).long().to(device)
        map_data = {"map": map_img_tensor}

        pred_map = self.map_encoder(map_data)
        f_map = pred_map["map_features"][0]
        #plt.imshow(f_map[0].mean(dim=0).cpu().detach().numpy(), cmap="jet")
        #plt.title("f_map Feature Map")
        #plt.show()
        f_map = torch.sigmoid(f_map)
        map_seg_pred = self.map_seg_head(f_map)
        loss_map_seg = self.bce_loss(map_seg_pred, gt_masks_map_down.float()) if gt_masks_map_down is not None else 0
        
        #start_time = time.time()
        init_center = Center_of_mass_initial_pairwise()
        
        
        X = f_bev[0]
        #X = self.norm_bev(X)
        X = torch.sigmoid(X)
        bev_seg_pred = self.bev_seg_head(X)
        loss_bev_seg = self.bce_loss(bev_seg_pred, gt_masks_bev.float()) if gt_masks_bev is not None else 0
        #visualize_feature_map(X, title="X Map")
        Y = f_map[0].unsqueeze(0)
        #Y = self.norm_map(Y)
        #visualize_feature_map(Y, title="Y Map")
        if com_initial:
            Y, _ = init_center(Y, X)
        X = X.unsqueeze(2)
        X = X.expand(-1, -1, 2, -1, -1)
        Y = Y.unsqueeze(2)
        Y = Y.expand(-1, -1, 2, -1, -1)
        X = F.interpolate(X, scale_factor=0.5, mode="trilinear", align_corners=True)
        Y = F.interpolate(Y, scale_factor=0.5, mode="trilinear", align_corners=True)
                
        #torch.autograd.set_detect_anomaly(True)

        warpped_x_list, y_list, affine_para_list = self.model(X, Y)
        seg_loss = self.lambda_bev * loss_bev_seg + self.lambda_map * loss_map_seg
        #print(f"C2F time: {(time.time() - start_time)*1000:.0f} seconds")
        
        return warpped_x_list, y_list, affine_para_list, seg_loss    
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
