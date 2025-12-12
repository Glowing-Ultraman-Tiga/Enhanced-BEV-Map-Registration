import os
from argparse import ArgumentParser

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from C2FViT_model import C2F_ViT_stage_pos, AffineCOMTransform, Center_of_mass_initial_pairwise
from Functions import save_img, load_4D, min_max_norm

from .mmdet3d.models.fusion_models.bevfusion import BEVFusion
from .maploc.models.map_encoder import MapEncoder
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

from mmengine import Config
from torchpack import distributed as dist
from torchpack.environ import auto_set_run_dir, set_run_dir
from torchpack.utils.config import configs


def prepare_osm(data_dir, osm_path, output_path, tile_margin=512, ppm=2):
    all_latlon = []
    for gps_path in data_dir.glob("2011_*/*/oxts/data/*.txt"):
        all_latlon.append(parse_gps_file(gps_path)[0])
    if not all_latlon:
        raise ValueError(f"Cannot find any GPS file in {data_dir}.")
    all_latlon = np.stack(all_latlon)
    projection = Projection.from_points(all_latlon)
    all_xy = projection.project(all_latlon)
    bbox_map = BoundaryBox(all_xy.min(0), all_xy.max(0)) + tile_margin

    plotter = GeoPlotter()
    plotter.points(all_latlon, "red", name="GPS")
    plotter.bbox(projection.unproject(bbox_map), "blue", "tiling bounding box")
    plotter.fig.write_html(data_dir / "split_kitti.html")

    tile_manager = TileManager.from_bbox(
        projection,
        bbox_map,
        ppm,
        path=osm_path,
    )
    tile_manager.save(output_path)
    return tile_manager

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument("--modelpath", type=str,
                        dest="modelpath",
                        default='../Model/C2FViT_affine_COM_pairwise_stagelvl3_118000.pth',
                        help="Pre-trained Model path")
    parser.add_argument("--savepath", type=str,
                        dest="savepath", default='../Result',
                        help="path for saving images")
    #parser.add_argument("--fixed", type=str,
     #                   dest="fixed", default='../Data/image_B.nii.gz',
      #                  help="fixed image")
    #parser.add_argument("--moving", type=str,
     #                   dest="moving", default='../Data/image_A.nii.gz',
      #                  help="moving image")
    parser.add_argument("--com_initial", type=bool,
                        dest="com_initial", default=True,
                        help="True: Enable Center of Mass initialization, False: Disable")
    opt = parser.parse_args()

    savepath = opt.savepath
    #fixed_path = opt.fixed
    #moving_path = opt.moving
    com_initial = opt.com_initial
    if not os.path.isdir(savepath):
        os.mkdir(savepath)

    use_cuda = True
    device = torch.device("cuda" if use_cuda else "cpu")

   
   
   mapencoder_conf = {
        "embedding_dim": 256,  # 嵌入维度
        "output_dim": 512,  # 输出维度（如果没有 Backbone 配置时使用此项）
        "num_classes": {
            "areas": 10,   # 'areas' 类别的数量
            "ways": 20,    # 'ways' 类别的数量
            "nodes": 30    # 'nodes' 类别的数量
        },
        "backbone": {  # Backbone 配置
            "type": "ResNet",
            "depth": 50,
            "output_dim": 512  # 输出维度
        },
        "unary_prior": True  # 是否使用 unary prior
    }
    
    parser = argparse.ArgumentParser()
    args, opts = parser.parse_known_args()

    configs.load(args.config, recursive=True)
    configs.update(opts)

    cfg = Config(recursive_eval(configs), filename=args.config)
    
    datasets = [build_dataset(cfg.data.test)]
    dataset = dataset if isinstance(dataset, (list, tuple)) else [dataset]
    
    
    data_loaders = [
        build_dataloader(
            ds,
            cfg.data.samples_per_gpu,
            cfg.data.workers_per_gpu,
            None,
            dist=distributed,
            seed=cfg.seed,
        )
        for ds in dataset
    ]
    
    for batch in data_loaders:
    
        img = batch['img']
        points = batch['points']
        camera2ego = batch['camera2ego']
        lidar2ego = batch['lidar2ego']
        lidar2camera = batch['lidar2camera']
        lidar2image = batch['lidar2image']
        camera_intrinsics = batch['camera_intrinsics']
        camera2lidar = batch['camera2lidar']
        img_aug_matrix = batch['img_aug_matrix']
        lidar_aug_matrix = batch['lidar_aug_matrix']
        metas = batch['metas']
        depths = batch['depths']
        radar = batch['radar']
        gt_masks_bev = batch['gt_masks_bev']
        gt_bboxes_3d = batch['gt_bboxes_3d']
        gt_labels_3d = batch['gt_labels_3d']
    
    #bevfusion = BEVFusion(encoders=your_bevfusion_conf['encoders'],  # 摄像头、激光雷达等的编码器配置
     #                     fuser=your_bevfusion_conf['fuser'],        # 融合器配置
      #                    decoder=your_bevfusion_conf['decoder'],    # 解码器配置
       #                   heads=your_bevfusion_conf['heads'],        # 输出头配置
        #                  **your_bevfusion_conf.get('kwargs', {})).cuda()
    tile_manager = prepare_osm(data_dir, osm_path, tiles_path, ppm)
    
    map_data = {
        "areas": [],
        "ways": [],
        "nodes": [],
    }
    for tile in tile_manager.tiles.values():
        
        for area in tile.map_data.areas.values():
            map_data["areas"].append(area)
        for way in tile.map_data.ways.values():
            map_data["ways"].append(way)
        for node in tile.map_data.nodes.values():
            map_data["nodes"].append(node)
    
            
    
    
    bevfusion = build_model(cfg.model).to(device)
    map_encoder = MapEncoder(mapencoder_conf).to(device)
   
    model = C2F_ViT_stage_pos(img_size=128, patch_size=[3, 7, 15], stride=[2, 4, 8], num_classes=12,
                          embed_dims=[256, 256, 256],
                          num_heads=[2, 2, 2], mlp_ratios=[2, 2, 2], qkv_bias=False, qk_scale=None, drop_rate=0.,
                          attn_drop_rate=0., norm_layer=nn.Identity,
                          depths=[4, 4, 4], sr_ratios=[1, 1, 1], num_stages=3, linear=False).to(device)

    print(f"Loading model weight {opt.modelpath} ...")
    model.load_state_dict(torch.load(opt.modelpath))
    model.eval()

    affine_transform = AffineCOMTransform().cuda()
    init_center = Center_of_mass_initial_pairwise()
    
    _, f_bev = bevfusion(
        img=img,
        points=points,
        camera2ego=camera2ego,
        lidar2ego=lidar2ego,
        lidar2camera=lidar2camera,
        lidar2image=lidar2image,
        camera_intrinsics=camera_intrinsics,
        camera2lidar=camera2lidar,
        img_aug_matrix=img_aug_matrix,
        lidar_aug_matrix=lidar_aug_matrix,
        metas=metas,
        depths=depths,
        radar=radar,
        gt_masks_bev=gt_masks_bev,
        gt_bboxes_3d=gt_bboxes_3d,
        gt_labels_3d=gt_labels_3d
    )
    #labels = map_encoder()
    pred = {}
    pred_map = pred["map"] = map_encoder(map_data)
    f_map = pred_map["map_features"][0]
    
    f_bev = min_max_norm(f_bev)
    f_map = min_max_norm(f_map)


    f_map = np.reshape(f_map, (1,) + f_map.shape)
    f_bev = load_4D(f_bev)

    f_bev = min_max_norm(f_bev)
    f_map = min_max_norm(f_map)
    f_bev = torch.from_numpy(f_bev).float().to(device).unsqueeze(dim=0)
    f_map = torch.from_numpy(f_map).float().to(device).unsqueeze(dim=0)

    with torch.no_grad():
        if com_initial:
            f_bev, init_flow = init_center(f_bev, f_map)

        X_down = F.interpolate(f_map, scale_factor=0.5, mode="trilinear", align_corners=True)
        Y_down = F.interpolate(f_bev, scale_factor=0.5, mode="trilinear", align_corners=True)

        warpped_x_list, y_list, affine_para_list = model(X_down, Y_down)
        X_Y, affine_matrix = affine_transform(f_bev, affine_para_list[-1])

        X_Y_cpu = X_Y.data.cpu().numpy()[0, 0, :, :, :]
        save_img(X_Y_cpu, f"{savepath}/warped_{moving_base}", header=header, affine=affine)

    print("Result saved to :", savepath)