# Copyright (c) Meta Platforms, Inc. and affiliates.

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseModel
from .feature_extractor import FeatureExtractor
torch.backends.cudnn.enabled = False
#from omegaconf import OmegaConf, DictConfig, ListConfig, is_config


class MapEncoder(BaseModel):
    default_conf = {
        "embedding_dim": "???",
        "output_dim": None,
        "num_classes": "???",
        "backbone": "???",
        "unary_prior": False,
    }

    def _init(self, conf):
        self.embeddings = torch.nn.ModuleDict(
            {
                k: torch.nn.Embedding(n + 1, conf.embedding_dim)
                for k, n in conf.num_classes.items()
            }
        )
        input_dim = len(conf.num_classes) * conf.embedding_dim
        output_dim = conf.output_dim
        if output_dim is None:
            output_dim = conf.backbone.output_dim
        if conf.unary_prior:
            output_dim += 1
        if conf.backbone is None:
            self.encoder = nn.Conv2d(input_dim, output_dim, 1)
        elif conf.backbone == "simple":
            self.encoder = nn.Sequential(
                nn.Conv2d(input_dim, 128, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 128, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, output_dim, 3, padding=1),
            )
        else:
            self.encoder = FeatureExtractor(
                {
                    **conf.backbone,
                    "input_dim": input_dim,
                    "output_dim": 512,
                }
            )
    
    def _forward(self, data):
        #print("shape: ", data[:, i])
        embeddings = [
            self.embeddings[k](data["map"][:, i])
            for i, k in enumerate(("drivable_area", "road_segment", "road_block", "lane", "ped_crossing", "walkway", "stop_line", "carpark_area", "road_divider", "lane_divider", "traffic_light"))
        ]
        embeddings = torch.cat(embeddings, dim=-1).permute(0, 3, 1, 2)
        #print(embeddings.shape)
        if isinstance(self.encoder, BaseModel):
            features = self.encoder({"image": embeddings})["feature_maps"]
        else:
            features = [self.encoder(embeddings)]
        features = [F.interpolate(f, size=(128, 128), mode='bilinear', align_corners=True) for f in features]
        features = [F.conv2d(f, weight=torch.randn(512, f.size(1), 1, 1).to(f.device)) for f in features]
        #f_map_resized = torch.stack([f_map_resized, f_map_resized], dim=0)
        pred = {}
        if self.conf.unary_prior:
            pred["log_prior"] = [f[:, -1] for f in features]
            features = [f[:, :-1] for f in features]
        pred["map_features"] = features
        return pred
