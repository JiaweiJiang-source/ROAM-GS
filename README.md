<div align="center">

<a href="https://roamgs.github.io/"><img src="docs/assets/cover.png" width="100%" alt="ROAM-GS · Go Far, Look Less. A camera trajectory through a reconstructed home."></a>

<h1>Go Far, Look Less: Active Multi-Room Reconstruction with Persistent Goals and Selective Views</h1>

Jiawei Jiang¹, Haonan Zhou¹, Wendi Hu¹, Jiabei Hu¹, Yina Xiang¹, Kaiyue Zhou²<sup>&#42;</sup>, [Gaoang Wang](https://cvnext.github.io/)¹<sup>&#42;</sup>

¹ Zhejiang University &nbsp; · &nbsp; ² Chengdu Minto Tech &nbsp; · &nbsp; <sup>&#42;</sup> Corresponding authors

[![arXiv](https://img.shields.io/badge/arXiv-2611.30802-B31B1B)](https://arxiv.org/abs/2611.30802)
[![Project page](https://img.shields.io/badge/Project_page-ROAM--GS-684384)](https://roamgs.github.io/)
[![Method](https://img.shields.io/badge/Method-Overview-397c83)](https://roamgs.github.io/#overview)

[Installation](#installation) · [Datasets](#datasets) · [Run](#reconstruct-a-home) · [Evaluation](#evaluation) · [Video export](#export-an-mp4) · [Citation](#citation) · [Demo](#demo)

<p align="center">
<a href="https://roamgs.github.io/static/replays/hs102816615.mp4"><img src="docs/assets/scenes/hs102816615.webp" width="24%" alt="Watch the reconstruction of an HSSD home with dark walls and a central passage"></a>
<a href="https://roamgs.github.io/static/replays/hs103997643_171030747.mp4"><img src="docs/assets/scenes/hs103997643_171030747.webp" width="24%" alt="Watch the reconstruction of an HSSD home with a light wood living area"></a>
<a href="https://roamgs.github.io/static/replays/hs103997895_171031182.mp4"><img src="docs/assets/scenes/hs103997895_171031182.webp" width="24%" alt="Watch the reconstruction of an HSSD home with adjoining wood-floored rooms"></a>
<a href="https://roamgs.github.io/static/replays/hs102816852.mp4"><img src="docs/assets/scenes/hs102816852.webp" width="24%" alt="Watch the reconstruction of an HSSD home with a long, narrow floor plan"></a>
<br>
<a href="https://roamgs.github.io/static/replays/hm824.mp4"><img src="docs/assets/scenes/hm824.webp" width="24%" alt="Watch the reconstruction of an HM3D home with a broad central living area"></a>
<a href="https://roamgs.github.io/static/replays/hm829.mp4"><img src="docs/assets/scenes/hm829.webp" width="24%" alt="Watch the reconstruction of an HM3D home with a branching floor plan"></a>
<a href="https://roamgs.github.io/static/replays/hm896.mp4"><img src="docs/assets/scenes/hm896.webp" width="24%" alt="Watch the reconstruction of an HM3D home with a bright, wood-floored hall"></a>
<a href="https://roamgs.github.io/static/replays/hm898.mp4"><img src="docs/assets/scenes/hm898.webp" width="24%" alt="Watch the reconstruction of an HM3D home with rooms along a corridor"></a>
<br>
<sub>HSSD (top) · HM3D (bottom) · Select a scene for the full video.</sub>
</p>

</div>

**How far should a camera travel before taking its next image?** ROAM-GS builds a 3D Gaussian map of a home from a fixed budget of RGB-D captures. The agent can keep a distant room as its goal, cross a hallway without taking redundant images, then pick a view that reveals new surfaces or improves an incomplete reconstruction. Mapping starts with the first capture and requires no pretrained ROAM-GS weights.

> **Code coming soon.** This repository currently contains the project guide and visualizations. The commands below require the full source release. The [demo](#demo) runs in your browser.

## Installation

The reference setup uses **Ubuntu 22.04 x86-64**, an NVIDIA RTX 4090, CUDA Toolkit **12.4**, GCC 11 and headless EGL. Use a working NVIDIA driver, a CUDA development installation with `nvcc` and Conda. The environment pins Python 3.9.25, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124 and NumPy 1.26.4.

<details>
<summary>Ubuntu build prerequisites</summary>

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake git pkg-config \
  libjpeg-dev libglm-dev libgl1-mesa-dev libegl1-mesa-dev \
  mesa-utils xorg-dev freeglut3-dev ffmpeg
```

Headless simulation also needs the NVIDIA EGL runtime. FFmpeg must have the libx264 encoder for the video commands below.

</details>

From the project root, create the environment and build Habitat-Sim with Bullet and the Gaussian rasterizer. Set `CUDA_HOME` to the toolkit directory on your machine.

```bash
export CUDA_HOME=/usr/local/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"
export PYTHONNOUSERSITE=1
nvidia-smi
nvcc --version

conda env create -f environment.yml
conda activate roam-gs
bash scripts/install_dependencies.sh
```

Check the compiled modules before collecting a scene.

```bash
python - <<'PY'
import torch, habitat_sim, open3d
from diff_gaussian_rasterization_2d import _C
assert torch.cuda.is_available(), "Check the NVIDIA driver and GPU visibility"
assert habitat_sim.built_with_bullet, "Rebuild Habitat-Sim with Bullet"
print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)
print(habitat_sim.__version__, open3d.__version__, _C.__file__)
PY
python run.py --help
```

See `docs/installation.md` for build options. Use `MAX_JOBS=2 bash scripts/install_dependencies.sh` if the compiler runs out of host memory.

## Datasets

Obtain the assets from the dataset providers and preserve their directory layout. Scene registrations contain starting poses and paths relative to `--data-root`. They do not include meshes, textures or evaluation caches.

| Dataset | Example scene | Files relative to the data root |
| --- | --- | --- |
| [HM3D](https://github.com/matterport/habitat-matterport-3dresearch) | `hm824` | `00824-Dd4bFSTQ8gi/Dd4bFSTQ8gi.basis.glb` |
| [HSSD](https://huggingface.co/datasets/hssd/hssd-hab) | `hssd615` | `hssd-hab.scene_dataset_config.json`, `scenes/102816615.scene_instance.json`, `stages/102816615.glb` and referenced objects and textures |

If your HM3D download has a `val/` directory, use the folder directly containing `00824-Dd4bFSTQ8gi/`. Substitute your paths below.

```bash
HM3D_ROOT=/path/to/hm3d_v0.2
HSSD_ROOT=/path/to/hssd-hab
RUN=runs/hm824
python run.py --scene hm824 --data-root "$HM3D_ROOT" --output "$RUN" --check-data
```

`--check-data` resolves the configuration and checks the files declared in it. Habitat loads the scene and its referenced assets when collection starts.

## Reconstruct a home

Use a fresh output directory for every run. For a quick GPU and EGL check, collect two frames. A successful run records 2 accepted frames and 20 optimizer steps in `runs/smoke/STATUS.json`.

```bash
python run.py --scene hm824 --data-root "$HM3D_ROOT" --output runs/smoke \
  --protocol paper10 --mode room-route --seed 23 --views 2
```

**O300** means 300 RGB-D captures. To use the settings shown in the eight-scene demo, run either example. The helper sets seed 23 and saves a trained map every 25 captures.

```bash
bash scripts/o300.sh hm824 "$HM3D_ROOT" "$RUN" --mode room-route
bash scripts/o300.sh hssd615 "$HSSD_ROOT" runs/hssd615 --mode room-route
```

| Entry point | Planner | What changes |
| --- | --- | --- |
| `python run.py` with the full `paper10` method | `local` by default | Groups nearby repair targets. The default budget is 500 captures. |
| `bash scripts/o300.sh` | `detail` by default | Selects complementary views of surface defects and adjusts the mapping sampler. |
| Project demo | Explicit `--mode room-route` | Also checks nearby surface quality before departure and estimates repeated travel on repair routes. |

All three use 10 optimizer steps per capture. Keep `observations/`, `TIMELINE.json` and `checkpoints/` alongside `map/map_final.th` for evaluation and video export. See `docs/planner.md` and `docs/inspection.md`.

## Evaluation

To evaluate **O100, O300 and O500** from a single trajectory, collect 500 views and save all three checkpoints. The trajectory report measures travelled distance and repeated segments without a reference cache.

```bash
python run.py --scene hm813 --data-root "$HM3D_ROOT" --output runs/hm813-local \
  --protocol paper10 --mode local --seed 23 --views 500 --checkpoints 100 300 500
python evaluation/trajectory.py --run runs/hm813-local --views 100 300 500 \
  --output results/hm813-local/trajectory.json
```

<details>
<summary>Score held-out views and surface geometry</summary>

The seven camera lists in `evaluation/splits/` fix the test poses. The corresponding benchmark caches must be supplied separately. For `hm813`, set `REF` to the matching directory containing `cameras.json`, `references/` and `reference_surface.npy`.

```bash
REF=/path/to/hm813/eval1600positions
for O in 100 300 500; do
  python evaluation/checkpoint.py --run runs/hm813-local --views "$O" \
    --test-views evaluation/splits/hm813.json --reference-root "$REF" \
    --output "results/hm813-local/O$O"
done
```

Read each `summary.json` for PSNR, surface coverage, Chamfer distance, path length and timing. Add `--perceptual` for SSIM and LPIPS. The first LPIPS run may download AlexNet weights. The guide in `docs/experiments.md` covers RGB evaluation without a registered cache, Replica, ablations and PLY export.

</details>

A single seed on one home is an individual run. Paper tables aggregate results across scenes and seeds. Use the same protocol, planner and reference set when comparing runs.

## Export an MP4

Use the completed HM3D `hm824` run. This command writes a 24-second reconstruction and a 3-second orbit with a six-metre trail. The clean export omits labels, counters and metrics. At saved checkpoints it restores trained maps. Between checkpoints it adds the recorded RGB-D observations without repeating optimization.

```bash
RUN=runs/hm824
python evaluation/replay.py --run "$RUN" --views 300 --width 1600 \
  --azimuth -25 --sweep 72 --elevation 41 --cut-z 1.97 \
  --seconds 24 --hold 3 --fps 30 --trail 6 --clean --output results/home.mp4
```

<details>
<summary>Add Cov10 and its change in percentage points</summary>

Run this command with a fresh destination to display the measurements in the upper right. It builds an offline reference, measures each saved map and writes `clean.mp4`, `replay.mp4` and `coverage.json`.

```bash
bash scripts/coverage_video.sh "$RUN" results/hm824-cov \
  --azimuth -25 --sweep 72 --elevation 41 --cut-z 1.97
```

Cov10 is the percentage of reference surface points less than 10 cm from the reconstructed surface. The overlay holds the last measured value until the next checkpoint. Use the same reference for comparisons. A newly generated reference can differ from the benchmark cache. The guide in `docs/coverage.md` lists the camera angles for all eight scenes and the commands for a four-panel MP4.

</details>

## Citation

<details>
<summary>BibTeX</summary>

```bibtex
@misc{jiang2026farlooklessactive,
  title         = {Go Far, Look Less: Active Multi-Room Reconstruction with Persistent Goals and Selective Views},
  author        = {Jiawei Jiang and Haonan Zhou and Wendi Hu and Jiabei Hu and Yina Xiang and Kaiyue Zhou and Gaoang Wang},
  year          = {2026},
  eprint        = {2611.30802},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.30802}
}
```

</details>

## Acknowledgments and licenses

ROAM-GS builds on [ActiveGS](https://github.com/dmar-bonn/active-gs), [Habitat-Sim](https://github.com/facebookresearch/habitat-sim) and the [Gaussian surfel rasterizer](https://github.com/liren-jin/diff-gaussian-rasterization_2d). The rasterizer has separate non-commercial research and evaluation terms. HSSD and HM3D assets remain subject to their dataset terms. See `THIRD_PARTY.md`. No license has been selected for the original ROAM-GS code.

## Demo

<a href="https://roamgs.github.io/#scenes"><img src="docs/assets/scenes.webp" width="100%" alt="Eight incremental reconstructions. Four HSSD homes in the top row and four HM3D homes in the bottom row."></a>

[Watch all eight scenes at full length](https://roamgs.github.io/#scenes) · [Explore the 3D comparisons](https://roamgs.github.io/#comparison)

The orange frustum marks the camera and the colored trail shows its recent travel. The montage speeds up playback. The video timeline follows capture count, so it does not measure collection time.
