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
<a href="https://roamgs.github.io/#comparison"><img src="docs/assets/scenes/hssd-1.webp" width="24%" alt="Compare reconstructions · HSSD home with dark walls and a central passage"></a>
<a href="https://roamgs.github.io/#comparison"><img src="docs/assets/scenes/hssd-2.webp" width="24%" alt="Compare reconstructions · HSSD home with a light wood living area"></a>
<a href="https://roamgs.github.io/#comparison"><img src="docs/assets/scenes/hssd-3.webp" width="24%" alt="Compare reconstructions · HSSD home with adjoining wood-floored rooms"></a>
<a href="https://roamgs.github.io/#comparison"><img src="docs/assets/scenes/hssd-4.webp" width="24%" alt="Compare reconstructions · HSSD home with a long, narrow floor plan"></a>
<br>
<a href="https://roamgs.github.io/#comparison"><img src="docs/assets/scenes/hm3d-1.webp" width="24%" alt="Compare reconstructions · HM3D home with a broad central living area"></a>
<a href="https://roamgs.github.io/#comparison"><img src="docs/assets/scenes/hm3d-2.webp" width="24%" alt="Compare reconstructions · HM3D home with a branching floor plan"></a>
<a href="https://roamgs.github.io/#comparison"><img src="docs/assets/scenes/hm3d-3.webp" width="24%" alt="Compare reconstructions · HM3D home with a bright, wood-floored hall"></a>
<a href="https://roamgs.github.io/#comparison"><img src="docs/assets/scenes/hm3d-4.webp" width="24%" alt="Compare reconstructions · HM3D home with rooms along a corridor"></a>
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

Download [HSSD](https://huggingface.co/datasets/hssd/hssd-hab), [HM3D](https://github.com/matterport/habitat-matterport-3dresearch) or [Replica](https://github.com/facebookresearch/Replica-Dataset). Place the dataset you use under `data/` and keep its original filenames and subfolders.

```text
data/
├── hssd/
│   ├── hssd-hab.scene_dataset_config.json
│   ├── scenes/*.scene_instance.json
│   ├── stages/*.glb
│   └── objects/
├── hm3d/
│   └── val/*/*.basis.glb
└── replica/
    └── */
        ├── mesh.ply
        ├── textures/
        └── habitat/
            ├── info_semantic.json
            ├── mesh_semantic.ply
            └── mesh_semantic.navmesh
```

## Reconstruct a home

Use the name of a file in `configs/scenes/` without its `.json` extension as `<id>`. Use a new output directory for each run.

```bash
ID="<id>"
python run.py --scene "$ID" --output "runs/$ID"
```

HSSD and HM3D use 300 RGB-D captures, seed 23 and a checkpoint every 25 captures. Replica uses the capture budget in its scene file.

## Evaluation

Measure path length and repeated travel at O100, O300 and O500 on one HSSD or HM3D trajectory.

```bash
ID="<id>"
RUN="runs/$ID-o500"
python run.py --scene "$ID" --output "$RUN" --views 500 --checkpoints 100 300 500
python evaluation/trajectory.py --run "$RUN" --views 100 300 500 \
  --output "results/$ID-o500/trajectory.json"
```

<details>
<summary>Evaluate held-out views and surface geometry</summary>

Choose a scene with an `evaluation/splits/<id>.json` file. Set `REF` to the matching cache containing `cameras.json`, `references/` and `reference_surface.npy`.

```bash
REF="/path/to/$ID/eval1600positions"
for O in 100 300 500; do
  python evaluation/checkpoint.py --run "$RUN" --views "$O" \
    --test-views "evaluation/splits/$ID.json" --reference-root "$REF" \
    --output "results/$ID-o500/O$O"
done
```

Each `summary.json` reports PSNR, surface coverage, Chamfer distance, path length and runtime. Add `--perceptual` for SSIM and LPIPS.

</details>

## Export an MP4

For HSSD or HM3D, set `ID` and `RUN` below. Skip the `bash` line if you already have a completed O300 run.

```bash
ID="<id>"
RUN="runs/$ID-video"
bash scripts/o300.sh "$ID" "$RUN"
```

```bash
python evaluation/replay.py --run "$RUN" --width 1600 --seconds 24 --clean \
  --output "results/$ID.mp4"
```

## License

The [MIT License](LICENSE) covers original ROAM-GS code only. The [Gaussian rasterizer](https://github.com/liren-jin/diff-gaussian-rasterization_2d/blob/53be5e91b2d81081ae0829d5b5c16d47b98293fb/LICENSE.md) is licensed for non-commercial research and evaluation. See [third-party notices](THIRD_PARTY.md) for the terms governing dependencies, datasets and previews.

## Acknowledgements

ROAM-GS builds on the following projects.

- [ActiveGS](https://github.com/dmar-bonn/active-gs)
- [Habitat-Sim](https://github.com/facebookresearch/habitat-sim)
- [Gaussian Surfel Rasterizer](https://github.com/liren-jin/diff-gaussian-rasterization_2d)
- [PyTorch3D](https://github.com/facebookresearch/pytorch3d)
- [pixelSplat](https://github.com/dcharatan/pixelsplat)

We thank the authors for sharing their code. The previews show ROAM-GS reconstructions of [HSSD](https://creativecommons.org/licenses/by-nc/4.0/) and [HM3D](https://matterport.com/legal/matterport-end-user-license-agreement-academic-use-model-data) homes.

## Citation

If you find our work useful, please cite:

```bibtex
@misc{jiang2026farlooklessactive,
  title         = {Go Far, Look Less: Active Multi-Room Reconstruction
                   with Persistent Goals and Selective Views},
  author        = {{Jiawei Jiang, Haonan Zhou, Wendi Hu, Jiabei Hu,
                    Yina Xiang, Kaiyue Zhou, Gaoang Wang}},
  year          = {2026},
  eprint        = {2611.30802},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.30802}
}
```

[BibTeX for citation managers (seven individual authors)](citation.bib)
