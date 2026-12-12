# [ACCV 2026] RTAformer: Relation-Transition-Aware Transformer for Video Scene Graph Generation

<div align="center">



<a href="https://openaccess.thecvf.com/content/ACCV2026/html/Heo_Relation-Transition-Aware_Transformer_for_Video_Scene_Graph_Generation_ACCV_2026_paper.html"><img src="assets/cvf-badge.png" height="20" alt="CVF Open Access"></a>
<a href="https://arxiv.org/abs/2610.20091"><img src="https://img.shields.io/badge/arXiv-2610.20091-B31B1B?logo=arxiv&logoColor=white" height="20" alt="arXiv"></a>
<a href="https://huggingface.co/papers/2610.20091"><img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Paper-F59E0B" height="20" alt="Hugging Face Papers"></a>


</div>

Official repository for RTAformer, a relation-transition-aware framework for Video Scene Graph Generation (VidSGG).


## Overview
- Video scene graph generation models tend to keep the old predicate after the relation between the same subject and object has changed (relational semantic inertia).
- RTAformer models entity persistence and relation dynamics separately, uses the difference between relation queries of adjacent frames to update predicates, and aligns instance-pair queries 
across frames during training.



<p align="center">
  <img src="assets/teaser.png" width="100%" alt="Overview of RTAformer">
</p>



### News
- 💻 **Dec. 9, 2026:** Code Released.
- 📄 **Dec. 7, 2026:** Our paper is now available on [CVF Open Access](https://openaccess.thecvf.com/content/ACCV2026/html/Heo_Relation-Transition-Aware_Transformer_for_Video_Scene_Graph_Generation_ACCV_2026_paper.html).
- 📄 **Oct. 14, 2026:** Our paper is now available on [arXiv](https://arxiv.org/abs/2610.20091).
- 🎉 **Sep. 20, 2026:** Our paper was accepted to ACCV 2026.

### Installation

We recommend the following versions.

| Package | Version |
|---|---|
| Python | 3.10 |
| PyTorch / torchvision | 2.2 / 0.17.2 |

We use the DINOv2 backbones provided by timm.

### Dataset

We use Action Genome and follow the data setup of [OED](https://github.com/guanw-pku/OED).

1. Download the Charades videos (480p) and the Action Genome annotations, and extract the frames with the [Action Genome toolkit](https://github.com/JingweiJ/ActionGenome).
2. Put the COCO-style annotation [files](https://drive.google.com/drive/folders/1tdfAyYm8GGXtO2okAoH1WgVHVOTl1QYe?usp=share_link) in `annotations/`.

```
data/action-genome
├── annotations                    # gt annotations
│   ├── ag_train_coco_style.json
│   ├── ag_test_coco_style.json
│   └── ...
├── frames                         # sampled frames
└── videos                         # original videos
```

The scripts read the dataset from `data/action-genome`. Use a symbolic link or set `AG_PATH=/path/to/action-genome`.

### Checkpoints

Download the checkpoints from [GitHub Releases](https://github.com/sejong-rcv/RTAformer/releases/tag/v1.0.0) and put them in `exps/`.

| Stage | Backbone | File |
|---|---|---|
| spatial (init) | - | `spatial_base.pth` |
| spatial | ViT-S/14 | `spatial_ViT-S.pth` |
| spatial | ViT-B/14 | `spatial_ViT-B.pth` |
| spatial | ViT-L/14 | `spatial_ViT-L.pth` |
| temporal | ViT-S/14 | `temporal_ViT-S.pth` |
| temporal | ViT-B/14 | `temporal_ViT-B.pth` |
| temporal | ViT-L/14 | `temporal_ViT-L.pth` |

### Training

The spatial module is trained first. The temporal module is trained with the spatial module frozen.

```bash
bash scripts/train_spatial.sh     # starts from exps/spatial_base.pth
bash scripts/train_temporal.sh    # starts from exps/spatial_ViT-B.pth
```

Options are set with environment variables, e.g.

```bash
GPU_IDS=0,1,2,3 BACKBONE=vit_small_patch14_dinov2 PRETRAINED=exps/spatial_ViT-S.pth NUM_REF=4 bash scripts/train_temporal.sh
```

### Evaluation

Evaluation runs on one GPU (`GPU_ID`).

```bash
CKPT=exps/spatial_ViT-B.pth bash scripts/eval_spatial.sh
CKPT=exps/temporal_ViT-B.pth bash scripts/eval_temporal.sh
CKPT=exps/temporal_ViT-L.pth BACKBONE=vit_large_patch14_dinov2 NUM_REF=4 GPU_ID=0 bash scripts/eval_temporal.sh
```

R@K and mR@K (with and no constraint) are printed and saved in `exps/eval_results`.

### Acknowledgement

Our code is based on [OED](https://github.com/guanw-pku/OED), [DETR](https://github.com/facebookresearch/detr) and [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR).

We use [DINOv2](https://github.com/facebookresearch/dinov2) as the backbone.

### Citation

If you find RTAformer useful in your research, please consider citing our paper:

```bibtex
@InProceedings{Heo_2026_ACCV,
    author    = {Heo, Jaeyeon and Lim, Geuntaek and Choi, Yukyung},
    title     = {Relation-Transition-Aware Transformer for Video Scene Graph Generation},
    booktitle = {Proceedings of the Asian Conference on Computer Vision (ACCV)},
    month     = {December},
    year      = {2026},
    pages     = {5904-5920}
}
```