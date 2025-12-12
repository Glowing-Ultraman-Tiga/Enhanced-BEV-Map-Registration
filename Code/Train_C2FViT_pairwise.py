import matplotlib.pyplot as plt
import tqdm
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import glob
import sys
from argparse import ArgumentParser
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as Data
from torch.utils.data import TensorDataset, DataLoader
from C2FViT_model import C2F_ViT_stage_pos, AffineCOMTransform, Center_of_mass_initial_pairwise, multi_resolution_NCC, CombinedModel
from Functions import Dataset_epoch
from mmdet3d.models.fusion_models.bevfusion import BEVFusion
from maploc.models.map_encoder import MapEncoder

from mmengine import Config
from torchpack import distributed as dist
from torchpack.environ import auto_set_run_dir, set_run_dir
from torchpack.utils.config import configs

from Functions import min_max_norm

import argparse

from mmdet3d.apis import train_model
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import get_root_logger, convert_sync_batchnorm, recursive_eval
from mmdet.datasets import build_dataloader, replace_ImageToTensor
from nuscenes import NuScenes

from nuscenes.map_expansion.map_api import NuScenesMap
from nuscenes.map_expansion import arcline_path_utils
from nuscenes.map_expansion.bitmap import BitMap

from mmdet3d.datasets.dataset_wrappers import CBGSDataset
from mmdet3d.datasets.nuscenes_dataset import NuScenesDataset
from mmdet.datasets import DATASETS

from omegaconf import OmegaConf
from mmcv.parallel import DataContainer
from metrics import AngleError, AngleRecall, Location2DError, Location2DRecall
import math
import time
from tqdm import tqdm
import cv2
import io

data_root = "/media/ubuntu/KESU/C2FViT-main/data/nuscenes/"
nusc = NuScenes(version='v1.0-mini', dataroot=data_root, verbose=True)

def dice(im1, atlas):
    unique_class = np.unique(atlas)
    dice = 0
    num_count = 0
    for i in unique_class:
        if (i == 0) or ((im1 == i).sum() == 0) or ((atlas == i).sum() == 0):
            continue

        sub_dice = np.sum(atlas[im1 == i] == i) * 2.0 / (np.sum(im1 == i) + np.sum(atlas == i))
        dice += sub_dice
        num_count += 1
    return dice / num_count
    
def get_pose(nusc, sample_token):
        sd_record = None
        for record in nusc.sample_data:
            if record["sample_token"] == sample_token:
                sd_record = record
        pose_token = sd_record['ego_pose_token']

        pose_record = nusc.get('ego_pose', pose_token)
        translation = pose_record['translation']  
        rotation = pose_record['rotation'] 


        return translation, rotation
        
def get_location(nusc, sample_token):
        sample_record = nusc.get('sample', sample_token)
        scene_token = sample_record['scene_token']

    
        scene_record = nusc.get('scene', scene_token)
        log_token = scene_record['log_token']

    
        log_record = nusc.get('log', log_token)
        location = log_record['location']

        return location
        

            
def quaternion_to_euler(q):
    
    q = q / torch.norm(q, dim=-1, keepdim=True)

    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = torch.atan2(siny_cosp, cosy_cosp)
  
    sinp = 2.0 * (w * y - z * x)
    pitch = torch.where(torch.abs(sinp) >= 1, torch.sign(sinp) * (math.pi / 2), torch.asin(sinp))

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = torch.atan2(sinr_cosp, cosr_cosp)

    return torch.stack([yaw, pitch, roll], dim=-1)
    
def euler_to_matrix(euler_angles):
   
    batch_size = euler_angles.size(0)
    
  
    gamma = euler_angles[:,0].view(-1,1,1)
    beta = euler_angles[:,1].view(-1,1,1)  
    alpha = euler_angles[:,2].view(-1,1,1)
    
    cos_g = torch.cos(gamma)
    sin_g = torch.sin(gamma)
    cos_b = torch.cos(beta)
    sin_b = torch.sin(beta) 
    cos_a = torch.cos(alpha)
    sin_a = torch.sin(alpha)
    
    zeros = torch.zeros_like(cos_g)
    ones = torch.ones_like(cos_g)
    Rz_rows = [
        torch.cat([cos_g, -sin_g, zeros], dim=2), 
        torch.cat([sin_g,  cos_g, zeros], dim=2),
        torch.cat([zeros,  zeros, ones], dim=2)
    ]
    Rz = torch.cat(Rz_rows, dim=1).view(batch_size, 3, 3)
    Ry_rows = [
        torch.cat([cos_b, zeros, sin_b], dim=2),
        torch.cat([zeros, ones, zeros], dim=2),
        torch.cat([-sin_b, zeros, cos_b], dim=2)
    ]
    Ry = torch.cat(Ry_rows, dim=1).view(batch_size, 3, 3)
    
    Rx_rows = [
        torch.cat([ones, zeros, zeros], dim=2),
        torch.cat([zeros, cos_a, -sin_a], dim=2),
        torch.cat([zeros, sin_a, cos_a], dim=2)
    ]
    Rx = torch.cat(Rx_rows, dim=1).view(batch_size, 3, 3)
    
    return torch.bmm(torch.bmm(Rz, Ry), Rx) 
    
def geometric_loss(pred_affine):
    pred_rot = pred_affine[:, 3:6] * math.pi
    pred_scale = pred_affine[:, 9:12]
    
    rot_mat = euler_to_matrix(pred_rot)
    ortho_loss = torch.norm(rot_mat @ rot_mat.transpose(1,2) - torch.eye(3, device=rot_mat.device), dim=(1,2)).mean()
    
    scale_loss = F.mse_loss(pred_scale, torch.clamp(pred_scale, 0.5, 1.5))
    
    return 0.5 * ortho_loss + 0.1 * scale_loss
    
def pose_loss(pred_trans, pred_rot, gt_trans, gt_rot):
    trans_loss = F.smooth_l1_loss(pred_trans, gt_trans)
    rot_loss = 1 - torch.cosine_similarity(pred_rot, gt_rot, dim=-1).mean()
    return trans_loss + 0.5 * rot_loss
        
from PIL import Image       
        
def preload_all_maps(nusc, map_names, dataroot, dpi=100):
    preloaded_maps = {}
    full_extents = {}
    scales = {}
    for map_name in map_names:
        nusc_map = NuScenesMap(dataroot=data_root, map_name=map_name)
        bitmap = BitMap(nusc_map.dataroot, nusc_map.map_name, 'basemap')

        full_extent = (
            nusc_map.explorer.canvas_min_x,
            nusc_map.explorer.canvas_min_y,
            nusc_map.explorer.canvas_max_x,
            nusc_map.explorer.canvas_max_y
        )
        x_min, y_min, x_max, y_max = full_extent
        width_m = x_max  #- x_min
        height_m = y_max #- y_min
        figsize = (width_m / dpi, height_m / dpi)
        

        fig, ax = nusc_map.render_layers(nusc_map.non_geometric_layers, figsize=figsize, bitmap=bitmap)
        ax.set_xlim([x_min, x_max])
        ax.set_ylim([y_min, y_max])
        ax.set_aspect('equal', 'box')
        fig.canvas.draw()
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=dpi, pad_inches=0.1)
        buf.seek(0)
        plt.close(fig)
        pil_img = Image.open(buf)
        img = np.array(pil_img)
        img = np.flipud(img)
        buf.close()
        
        

        rendered_width = img.shape[1]
        scale = rendered_width / width_m
        preloaded_maps[map_name] = img
        full_extents[map_name] = full_extent
        scales[map_name] = scale
    return preloaded_maps, full_extents, scales
    

def convert_pred_translation(pred_translation):
    x_norm, y_norm, z_norm = pred_translation
    x_phys = ((x_norm + 1) / 2) * 64 - 32
    y_phys = ((y_norm + 1) / 2) * 128 - 64  
    return torch.tensor([x_phys, y_phys, z_norm], device=pred_translation.device)
        
    
        
def move_data_to_device(obj, device):
    try:
        if isinstance(obj, torch.Tensor):
            return obj.to(device)
        elif isinstance(obj, DataContainer):
            data = obj.data
            return move_data_to_device(data, device)
        elif isinstance(obj, list):
            return [move_data_to_device(item, device) for item in obj]
        elif isinstance(obj, dict):
            return {k: move_data_to_device(v, device) for k, v in obj.items()}
        else:
            return obj
    except Exception as e:
        print(f"Error moving data to device: {e}")
        raise e
        
def train():
    print("Training C2FViT...")
    
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs='?', default="/media/ubuntu/KESU/C2FViT-main/configs/nuscenes/default.yaml", help="config file")
    parser.add_argument("model", nargs='?', default="/media/ubuntu/KESU/C2FViT-main/configs/nuscenes/seg/fusion-bev256d2-lss.yaml", help="config file")
    parser.add_argument("maped", nargs='?', default="/media/ubuntu/KESU/C2FViT-main/maploc/conf/orienternet.yaml", help="config file")
    args, opts = parser.parse_known_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    configs.load(args.config, recursive=True)
    cfg = Config(recursive_eval(configs), filename=args.config)
    opts = configs.update(opts)
    
    
    configs.load(args.model, recursive=True)
    model = Config(recursive_eval(configs), filename=args.model)
    
    
    maped = OmegaConf.load(args.maped)
    
    distributed = None
    
    
    datasets = [build_dataset(cfg.data.train)]
    datasets = datasets if isinstance(datasets, (list, tuple)) else [datasets]
    
    pixel_per_meter = 0.5
    loc_recall1 = Location2DRecall(threshold=1.0, pixel_per_meter=pixel_per_meter).to(device)
    loc_recall2 = Location2DRecall(threshold=2.0, pixel_per_meter=pixel_per_meter).to(device)
    loc_recall5 = Location2DRecall(threshold=5.0, pixel_per_meter=pixel_per_meter).to(device)
    loc_recall10 = Location2DRecall(threshold=10.0, pixel_per_meter=pixel_per_meter).to(device)

    angle_recall1 = AngleRecall(threshold=1.0).to(device)
    angle_recall2 = AngleRecall(threshold=2.0).to(device)
    angle_recall5 = AngleRecall(threshold=5.0).to(device)
    angle_recall10 = AngleRecall(threshold=10.0).to(device)
    
    data_loaders = [
        build_dataloader(
            ds,
            cfg.data.samples_per_gpu,
            workers_per_gpu=0,
            num_gpus=1,
            dist=distributed,
            seed=cfg.seed,
            drop_last=True,
            shuffle=False
        )
        for ds in datasets
        
            
    ]
    
    bevfusion = build_model(model.model).to(device)
    map_encoder = MapEncoder(maped.model.map_encoder).to(device)
    model = C2F_ViT_stage_pos(img_size=64, patch_size=[15], stride=[8], num_classes=12, embed_dims=[256],
                          num_heads=[8], mlp_ratios=[2], qkv_bias=False, qk_scale=None, drop_rate=0.,
                          attn_drop_rate=0., norm_layer=nn.Identity, depths=[4], sr_ratios=[1], num_stages=1,
                          linear=False).to(device)
    #model = C2F_ViT_stage_pos(img_size=128, patch_size=[3, 7, 15], stride=[2, 4, 8], num_classes=12,
    #                      embed_dims=[256, 256, 256],
    #                      num_heads=[2, 2, 2], mlp_ratios=[2, 2, 2], qkv_bias=False, qk_scale=None, drop_rate=0.,
    #                      attn_drop_rate=0., norm_layer=nn.Identity,
    #                      depths=[4, 4, 4], sr_ratios=[1, 1, 1], num_stages=3, linear=False).to(device)
                          
    Combined_Model = CombinedModel(bevfusion, map_encoder, model, num_seg_classes=1).to(device)

    # print(sum(p.numel() for p in model.parameters() if p.requires_grad))

    affine_transform = AffineCOMTransform().to(device)
    init_center = Center_of_mass_initial_pairwise()

    loss_similarity = multi_resolution_NCC(win=5, scale=3)
    optimizer = torch.optim.Adam(Combined_Model.parameters(), lr=lr)
    lossall = np.zeros((10, iteration + 1))
    step = 1
    accumulation_steps = 4
    
    map_names = ["boston-seaport", "singapore-hollandvillage", "singapore-onenorth", "singapore-queenstown"]
    maps, full_extents, scales = preload_all_maps(nusc, map_names, data_root, dpi=100)
    #preloaded_masks, full_extents = preload_all_masks(nusc, map_names, data_root, dpi=100)
    with tqdm(total=iteration, desc="Overall Training Progress", unit="step") as pbar:  
        while step <= iteration:
            num = 0
            total_metrics = {
                "loss": 0,
                "loss_multiNCC": 0,
                "loc_error1": 0,
                "loc_error2": 0,
                "loc_error5": 0,
                "loc_error10": 0,
                "rot_error1": 0,
                "rot_error2": 0,
                "rot_error5": 0,
                "rot_error10": 0
            }
            loc_recall1.reset()
            loc_recall2.reset()
            loc_recall5.reset()
            loc_recall10.reset()
            angle_recall1.reset()
            angle_recall2.reset()
            angle_recall5.reset()
            angle_recall10.reset()
            with tqdm(total=len(data_loaders), desc=f"Step {step}/{iteration}", unit="loader") as step_pbar:
                for data_loader in data_loaders:
                    optimizer.zero_grad()
                    accumulated_loss = 0
                    with tqdm(total=len(data_loader), desc="Processing Batches", leave=False, unit="batch") as batch_pbar:
                        for batch_idx, batch in enumerate(data_loader):
                            batch = move_data_to_device(batch, device)
            
            
                            img = batch['img']
                            points = batch['points'][0]
                            camera2ego = batch['camera2ego'][0].clone().detach().float()
                            lidar2ego = batch['lidar2ego'][0].clone().detach().float()
                            lidar2camera = batch['lidar2camera'][0].clone().detach().float()
                            lidar2image = batch['lidar2image'][0].clone().detach().float()
                            camera_intrinsics = batch['camera_intrinsics'][0].clone().detach().float()
                            camera2lidar = batch['camera2lidar'][0].clone().detach().float()
                            img_aug_matrix = batch['img_aug_matrix'][0].clone().detach().float()
                            lidar_aug_matrix = batch['lidar_aug_matrix'][0].clone().detach().float()
                            metas = batch['metas'][0]
                            depths = batch['depths']
                            radar = batch['radar']
                            gt_masks_bev = None
                            gt_bboxes_3d = None
                            gt_labels_3d = None
                
                            warpped_x_list, y_list, affine_para_list, seg_loss = Combined_Model(img=img, points=points, camera2ego=camera2ego, lidar2ego=lidar2ego, lidar2camera=lidar2camera, lidar2image=lidar2image, camera_intrinsics=camera_intrinsics, camera2lidar=camera2lidar, img_aug_matrix=img_aug_matrix, lidar_aug_matrix=lidar_aug_matrix, metas=metas, depths=depths, com_initial=com_initial, maps=maps, full_extents=full_extents, scales=scales, radar=radar, gt_masks_bev=gt_masks_bev, gt_bboxes_3d=gt_bboxes_3d, gt_labels_3d=gt_labels_3d)
                
                            loss_multiNCC = loss_similarity(warpped_x_list[-1], y_list[-1])

                            loss = loss_multiNCC
                            geo_loss = geometric_loss(affine_para_list[-1])
                
                
                            pred_translation = affine_para_list[-1][0, 0:3]
                            pred_translation = convert_pred_translation(pred_translation)
                            pred_rotation = affine_para_list[-1][0, 3:6] * math.pi
                
                            sample_tokens = metas[0]['token']  
                            gt_translation = [0, 0, 0]

                            _, gt_rotation_quat = get_pose(nusc, sample_tokens)

                            gt_euler = quaternion_to_euler(torch.tensor(gt_rotation_quat, dtype=torch.float32).unsqueeze(0)).squeeze(0) 

           
                            gt_translation = torch.tensor(gt_translation, dtype=torch.float32).to(device) 
                            gt_euler = gt_euler.to(device) 
                            pos_loss = pose_loss(pred_translation, pred_rotation, gt_translation, gt_euler)
                            main_loss = 0.7 * loss_multiNCC + 0.3 * geo_loss + 1.0 * pos_loss
                            total_loss = main_loss + seg_loss
                            total_loss.backward()
                            accumulated_loss += total_loss.item()

           
                            loc_recall1.update(pred_translation, gt_translation)
                            loc_recall2.update(pred_translation, gt_translation)
                            loc_recall5.update(pred_translation, gt_translation)
                            loc_recall10.update(pred_translation, gt_translation)

                            angle_recall1.update(pred_rotation, gt_euler)
                            angle_recall2.update(pred_rotation, gt_euler)
                            angle_recall5.update(pred_rotation, gt_euler)
                            angle_recall10.update(pred_rotation, gt_euler)
            
            
                            total_metrics["loss"] += total_loss.item()
                            total_metrics["loss_multiNCC"] += loss_multiNCC.item()
                            total_metrics["loc_error1"] += loc_recall1.compute().item()
                            total_metrics["loc_error2"] += loc_recall2.compute().item()
                            total_metrics["loc_error5"] += loc_recall5.compute().item()
                            total_metrics["loc_error10"] += loc_recall10.compute().item()
                            total_metrics["rot_error1"] += angle_recall1.compute().item()
                            total_metrics["rot_error2"] += angle_recall2.compute().item()
                            total_metrics["rot_error5"] += angle_recall5.compute().item()
                            total_metrics["rot_error10"] += angle_recall10.compute().item()

                            if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(data_loader):
                                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                                optimizer.step()
                                optimizer.zero_grad()

                            num += 1
                            batch_pbar.update(1)
                step_pbar.update(1)
            
                  
            total_num = num
            print("total_num:", total_num)
            avg_metrics = {key: total / total_num for key, total in total_metrics.items()}
            tqdm.write(
                f'step {step} -> loss {avg_metrics["loss"]:.4f} - sim_NCC {avg_metrics["loss_multiNCC"]:.4f} - '
                f'loc_err1 {avg_metrics["loc_error1"]:.4f} - loc_err2 {avg_metrics["loc_error2"]:.4f} - '
                f'loc_err5 {avg_metrics["loc_error5"]:.4f} - loc_err10 {avg_metrics["loc_error10"]:.4f} - '
                f'rot_err1 {avg_metrics["rot_error1"]:.4f} - rot_err2 {avg_metrics["rot_error2"]:.4f} - '
                f'rot_err5 {avg_metrics["rot_error5"]:.4f} - rot_err10 {avg_metrics["rot_error10"]:.4f}'
            )

            step+=1
            pbar.update(1)
        
            model_dir = '../Model/' + model_name[0:-1]    
    
            if not os.path.isdir(model_dir):
                os.makedirs(model_dir)
            
            load_model = False
            if load_model is True:
                model_path = "../Model/LDR_LPBA_NCC_lap_share_preact_1_05_3000.pth"
                print("Loading weight: ", model_path)
                step = 3000
                model.load_state_dict(torch.load(model_path))
                temp_lossall = np.load("../Model/loss_LDR_LPBA_NCC_lap_share_preact_1_05_3000.npy")
                lossall[:, 0:3000] = temp_lossall[:, 0:3000]            

            if step > iteration:
                break
            print("one epoch pass")
    
        np.save(model_dir + '/loss' + model_name + 'stagelvl3.npy', avg_metrics) 
    
if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument("--modelname", type=str,
                        dest="modelname",
                        default='C2FViT_affine_COM_pairwise_',
                        help="Model name")
    parser.add_argument("--lr", type=float,
                        dest="lr", default=1e-4, help="learning rate")
    parser.add_argument("--iteration", type=int,
                        dest="iteration", default=50,
                        help="number of total iterations")
    parser.add_argument("--checkpoint", type=int,
                        dest="checkpoint", default=1000,
                        help="frequency of saving models")

    parser.add_argument("--com_initial", type=bool,
                        dest="com_initial", default=True,
                        help="True: Enable Center of Mass initialization, False: Disable")
    opt = parser.parse_args()

    lr = opt.lr
    iteration = opt.iteration
    n_checkpoint = opt.checkpoint
    #datapath = opt.datapath
    com_initial = opt.com_initial

    model_name = opt.modelname

    # Create and initalize log file
    if not os.path.isdir("../Log"):
        os.mkdir("../Log")

    log_dir = "../Log/" + model_name + ".txt"

    with open(log_dir, "a") as log:
        log.write("Validation Dice log for " + model_name[0:-1] + ":\n")

    print("Training %s ..." % model_name)
    train()
                
                
        
        
        
        
        
        
        
        
        