<div align="center">

<a href="https://roamgs.github.io/"><img src="docs/assets/cover.png" width="100%" alt="ROAM-GS · Go Far, Look Less. A camera trajectory through a reconstructed home."></a>

<h1>Go Far, Look Less: Active Multi-Room Reconstruction with Persistent Goals and Selective Views</h1>

Jiawei Jiang¹, Haonan Zhou¹, Wendi Hu¹, Jiabei Hu¹, Yina Xiang¹, Kaiyue Zhou²<sup>&#42;</sup>, [Gaoang Wang](https://cvnext.github.io/)¹<sup>&#42;</sup>

¹ Zhejiang University &nbsp; · &nbsp; ² Chengdu Minto Tech &nbsp; · &nbsp; <sup>&#42;</sup> Corresponding authors

[![arXiv](https://img.shields.io/badge/arXiv-2611.30802-B31B1B)](https://arxiv.org/abs/2611.30802)
[![Project page](https://img.shields.io/badge/Project_page-ROAM--GS-684384)](https://roamgs.github.io/)
[![Method](https://img.shields.io/badge/Method-Overview-397c83)](https://roamgs.github.io/#overview)

[Installation](#installation) · [Datasets](#datasets) · [Run](#reconstruct-a-home) · [Evaluation](#evaluation) · [Video export](#export-an-mp4) · [Citation](#citation)

<p align="center">
<a href="https://roamgs.github.io/#comparison"><img src="docs/assets/scenes/hs102816615.webp" width="24%" alt="Compare reconstructions · HSSD home with dark walls and a central passage"></a>
<a href="https://roamgs.github.io/#comparison"><img src="docs/assets/scenes/hs103997643_171030747.webp" width="24%" alt="Compare reconstructions · HSSD home with a light wood living area"></a>
<a href="https://roamgs.github.io/#comparison"><img src="docs/assets/scenes/hs103997895_171031182.webp" width="24%" alt="Compare reconstructions · HSSD home with adjoining wood-floored rooms"></a>
<a href="https://roamgs.github.io/#comparison"><img src="docs/assets/scenes/hs102816852.webp" width="24%" alt="Compare reconstructions · HSSD home with a long, narrow floor plan"></a>
<br>
<a href="https://roamgs.github.io/#comparison"><img src="docs/assets/scenes/hm824.webp" width="24%" alt="Compare reconstructions · HM3D home with a broad central living area"></a>
<a href="https://roamgs.github.io/#comparison"><img src="docs/assets/scenes/hm829.webp" width="24%" alt="Compare reconstructions · HM3D home with a branching floor plan"></a>
<a href="https://roamgs.github.io/#comparison"><img src="docs/assets/scenes/hm896.webp" width="24%" alt="Compare reconstructions · HM3D home with a bright, wood-floored hall"></a>
<a href="https://roamgs.github.io/#comparison"><img src="docs/assets/scenes/hm898.webp" width="24%" alt="Compare reconstructions · HM3D home with rooms along a corridor"></a>
</p>

</div>

ROAM-GS reconstructs a multi-room home from a limited number of RGB-D captures. The camera can cross a hallway without taking redundant images, then choose a view that reveals a new surface or fills a gap in the map.

> **Code coming soon.** The commands below require the full source release.

## Installation

Use Ubuntu 22.04 with an NVIDIA GPU, EGL, CUDA Toolkit 12.4 (`nvcc`) and Conda.

1. Install the system dependencies.

   ```bash
   sudo apt-get update
   sudo apt-get install -y build-essential cmake git pkg-config ffmpeg \
     libjpeg-dev libglm-dev libgl1-mesa-dev libegl1-mesa-dev \
     mesa-utils xorg-dev freeglut3-dev
   ```

2. Clone ROAM-GS.

   ```bash
   git clone https://github.com/JiaweiJiang-source/ROAM-GS.git
   cd ROAM-GS
   ```

3. Create the environment with Python 3.9 and PyTorch 2.6.

   ```bash
   conda env create -f environment.yml
   conda activate roam-gs
   ```

4. Build Habitat-Sim and the Gaussian rasterizer.

   ```bash
   export PYTHONNOUSERSITE=1
   bash scripts/install_dependencies.sh
   python run.py --help
   ```

## Datasets

Download either dataset and keep its original folder structure. The examples below use these paths.

| Dataset | Example `--data-root` | Scene ID | Terms |
| --- | --- | --- | --- |
| [HSSD](https://huggingface.co/datasets/hssd/hssd-hab) | `data/hssd-hab/` | `hssd615` | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [HM3D](https://github.com/matterport/habitat-matterport-3dresearch) | `data/hm3d/val/` | `hm824` | [Matterport academic use](https://matterport.com/legal/matterport-end-user-license-agreement-academic-use-model-data) |

For HSSD, point `--data-root` to the folder containing `hssd-hab.scene_dataset_config.json`. For HM3D, use the parent of the scene folders.

## Reconstruct a home

The default `room-route` planner uses 300 RGB-D captures (O300), seed 23 and a checkpoint every 25 captures. Use a new output directory for each run.

```bash
python run.py --scene hssd615 --data-root data/hssd-hab --output runs/hssd615
```

## Evaluation

Collect one trajectory and measure path length and repeated travel at O100, O300 and O500.

```bash
python run.py --scene hm813 --data-root data/hm3d/val --output runs/hm813-o500 \
  --protocol paper10 --mode room-route --seed 23 --views 500 --checkpoints 100 300 500

python evaluation/trajectory.py --run runs/hm813-o500 --views 100 300 500 \
  --output results/hm813-o500/trajectory.json
```

<details>
<summary>Evaluate held-out views and surface geometry</summary>

Set `REF` to the matching reference cache with `cameras.json`, `references/` and `reference_surface.npy`.

```bash
REF=/path/to/hm813/eval1600positions
for O in 100 300 500; do
  python evaluation/checkpoint.py --run runs/hm813-o500 --views "$O" \
    --test-views evaluation/splits/hm813.json --reference-root "$REF" \
    --output "results/hm813-o500/O$O"
done
```

Each `summary.json` reports PSNR, surface coverage, Chamfer distance, path length and runtime. Add `--perceptual` for SSIM and LPIPS.

</details>

## Export an MP4

To reproduce the HM3D example from the project page, first reconstruct the scene.

```bash
HM3D_ROOT=data/hm3d/val
RUN=runs/hm824
bash scripts/o300.sh hm824 "$HM3D_ROOT" "$RUN" --mode room-route
```

Once the run finishes, export the video.

```bash
python evaluation/replay.py --run "$RUN" --views 300 --width 1600 \
  --azimuth -25 --sweep 72 --elevation 41 --cut-z 1.97 \
  --seconds 24 --hold 3 --fps 30 --clean --output results/hm824.mp4
```

## License

A license for the original ROAM-GS code is pending. The [Gaussian rasterizer license](https://github.com/liren-jin/diff-gaussian-rasterization_2d/blob/53be5e91b2d81081ae0829d5b5c16d47b98293fb/LICENSE.md) permits non-commercial research and evaluation only.

## Acknowledgements

ROAM-GS builds on the following projects.

- [ActiveGS](https://github.com/dmar-bonn/active-gs)
- [Habitat-Sim](https://github.com/facebookresearch/habitat-sim)
- [Gaussian Surfel Rasterizer](https://github.com/liren-jin/diff-gaussian-rasterization_2d)
- [PyTorch3D](https://github.com/facebookresearch/pytorch3d)
- [pixelSplat](https://github.com/dcharatan/pixelsplat)

We thank the authors for sharing their code. The scene previews show our reconstructions of [HSSD and HM3D](#datasets) homes.

## Citation

If you use ROAM-GS in your research, please cite our paper.

```bibtex
@misc{jiang2026farlooklessactive,
  title         = {Go Far, Look Less: Active Multi-Room Reconstruction
                   with Persistent Goals and Selective Views},
  author        = {Jiawei Jiang and Haonan Zhou and Wendi Hu and Jiabei Hu
                   and Yina Xiang and Kaiyue Zhou and Gaoang Wang},
  year          = {2026},
  eprint        = {2611.30802},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.30802}
}
```
