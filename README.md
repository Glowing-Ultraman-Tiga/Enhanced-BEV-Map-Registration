

## Prerequisites

Python ≥ 3.8

PyTorch 1.10 – 2.1

NumPy

OpenCV

PyTorch3D (for geometric losses)

Shapely / Lanelet2 (for vector HD map processing)

mmdet3d

This implementation has been tested on Ubuntu 20.04, PyTorch 1.10, and NVIDIA RTX 3090.

Train Your Own Model
Step 0 (optional)

Prepare BEV feature datasets (e.g., generated from LiDAR/Camera or simulation).

Step 1

Edit the training script (e.g., Test_C2FViT_pairwise.py) and replace:

/PATH/TO/YOUR/DATA


with your dataset path.

Step 2

Run the training script:

python Code/Test_C2FViT_pairwise.py --config configs/nuscenes/seg/fusion-bev256d2-lss.yaml

Acknowledgement

This repository references or modifies components from:

BEVFusion

BEVFormer

C2FViT

Orienternet

Maplocnet

PyTorch3D

We thank the authors of the above projects for their great contributions.
