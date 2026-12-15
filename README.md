<div align="center">

# ROAM-GS

**Go Far, Look Less: Active Multi-Room Reconstruction with Persistent Goals and Selective Views**

Jiawei Jiang¹, Haonan Zhou¹, Wendi Hu¹, Jiabei Hu¹, Yina Xiang¹, Kaiyue Zhou²<sup>&#42;</sup>, [Gaoang Wang](https://cvnext.github.io/)¹<sup>&#42;</sup>

¹ Zhejiang University &nbsp; · &nbsp; ² Chengdu Minto Tech &nbsp; · &nbsp; <sup>&#42;</sup> Corresponding authors

[![arXiv](https://img.shields.io/badge/arXiv-2611.30802-B31B1B)](https://arxiv.org/abs/2611.30802)
[![Project page](https://img.shields.io/badge/Project_page-ROAM--GS-684384)](https://roamgs.github.io/)
[![Scene videos](https://img.shields.io/badge/Watch-8_scene_videos-087971)](https://roamgs.github.io/#scenes)

<a href="https://roamgs.github.io/#scenes">
  <img src="https://roamgs.github.io/static/replays/hs103997643_171030747.jpg" width="24%" alt="Reconstructed HSSD living area">
  <img src="https://roamgs.github.io/static/replays/hs103997895_171031182.jpg" width="24%" alt="Reconstructed HSSD apartment">
  <img src="https://roamgs.github.io/static/replays/hm824.jpg" width="24%" alt="Reconstructed HM3D apartment">
  <img src="https://roamgs.github.io/static/replays/hm829.jpg" width="24%" alt="Reconstructed HM3D home">
</a>

*Multi-room reconstructions on HSSD and HM3D. [Watch the maps grow](https://roamgs.github.io/#scenes).*

</div>

ROAM-GS builds a 3D Gaussian map of a home from a limited number of RGB-D captures. The agent can keep a distant room as its goal while crossing a hallway, choose when to take the next image, and revisit a surface if a new viewing angle could improve it. Mapping starts with the first capture. No pretrained ROAM-GS weights are required.

[Install](#installation) · [Run a scene](#reconstruct-a-home) · [Export an MP4](#export-an-mp4) · [Evaluate](#evaluation) · [Cite](#citation)

## Installation

> The implementation is being prepared for release. The commands below use the full source tree. [Watch the scene videos](https://roamgs.github.io/#scenes) without installing anything.

Use x86-64 Linux, an NVIDIA GPU, the CUDA 12.4 development toolkit and headless EGL. The host setup is described in `docs/installation.md`. From the repository root, create the Python 3.9 environment and build Habitat-Sim and the CUDA rasterizer.

```bash
conda env create -f environment.yml
conda activate roam-gs
export PYTHONNOUSERSITE=1
bash scripts/install_dependencies.sh
python run.py --help
```

## Reconstruct a home

Choose a registered scene from `configs/scenes/` in the full release and obtain its assets from the dataset provider.

| Dataset | Example | Where to point `--data-root` |
| --- | --- | --- |
| [HM3D](https://github.com/matterport/habitat-matterport-3dresearch) | `hm824` | Directory containing `00824-Dd4bFSTQ8gi/` |
| [HSSD](https://huggingface.co/datasets/hssd/hssd-hab) | `hssd615` | Folder containing `hssd-hab.scene_dataset_config.json`, `scenes/`, `stages/` and object assets |

**O300** means 300 RGB-D captures. To reproduce the setup used for the [gallery](https://roamgs.github.io/#scenes), choose a fresh run directory and set the data path. The data check validates the assets. The O300 script collects the sequence, using seed 23 and a trained checkpoint every 25 captures.

```bash
HM3D_ROOT=/path/to/hm3d_v0.2
RUN=runs/hm824
python run.py --scene hm824 --data-root "$HM3D_ROOT" --output "$RUN" --check-data
bash scripts/o300.sh hm824 "$HM3D_ROOT" "$RUN" --mode room-route
```

For HSSD, use `bash scripts/o300.sh hssd615 /path/to/hssd-hab runs/hssd615 --mode room-route`. The gallery recipe in `docs/coverage.md` lists all eight scene names and camera settings.

The gallery uses the optional `room-route` planner, which checks unfinished surfaces before leaving a room and accounts for retracing on a proposed repair route. The standard `python run.py` planner is `local`. Both use `paper10` with ten optimizer updates per capture. See `docs/experiments.md` for planner modes and protocols.

The final map is in `$RUN/map/map_final.th`. The run also saves the RGB-D observations, calibrated poses, `TIMELINE.json` and trained maps under `checkpoints/`. Keep the directory intact for replay and evaluation.

## Export an MP4

**Project video.** From the completed run above, render a silent orbiting cutaway with the camera and its most recent six metres of travel. `--clean` keeps the video free of titles, scene IDs, counters and metrics. No evaluation cache is required.

```bash
python evaluation/replay.py --run "$RUN" --views 300 --width 1600 \
  --azimuth -25 --sweep 72 --elevation 41 --cut-z 1.97 \
  --seconds 24 --hold 3 --fps 30 --trail 6 --clean --output results/home.mp4
```

To loop the MP4 on a web page, use a muted inline video.

```html
<video src="results/home.mp4" autoplay muted loop playsinline></video>
```

**Optional coverage overlay.** The command below writes a clean video and a second copy with only Cov10 and its change in the upper right. It builds an offline reference and evaluates each trained map. Use a fresh output directory.

```bash
bash scripts/coverage_video.sh "$RUN" results/hm824 \
  --azimuth -25 --sweep 72 --elevation 41 --cut-z 1.97
```

Open `results/hm824/clean.mp4` for the map alone or `results/hm824/replay.mp4` for the measurements. Cov10 is the percentage of fixed reference points within 10 cm of the reconstructed surface. Δ gives the change in percentage points since the preceding checkpoint.

At each checkpoint the replay loads the trained map. Between checkpoints it inserts newly captured RGB-D data without rerunning optimization. Measurements update only on trained maps. The full guides are in `docs/coverage.md` and `docs/replay.md`.

<details>
<summary>Combine four scenes into one synchronized MP4</summary>

Export each of the four runs with the same frame rate, duration, hold time and capture budget. In Bash, pass the clean clips and their corresponding measurements in the same order.

```bash
python evaluation/coverage_video.py \
  --clips results/{hm824,hm829,hssd615,hssd643}/clean.mp4 \
  --coverage results/{hm824,hm829,hssd615,hssd643}/coverage.json \
  --output results/four-scenes.mp4
```

</details>

## Evaluation

To evaluate O100, O300 and O500, collect **one continuous sequence** and score each saved prefix. This example uses HM3D 00813, which has a registered evaluation split in `evaluation/splits/hm813.json`.

```bash
python run.py --scene hm813 --data-root "$HM3D_ROOT" --output runs/hm813-local \
  --protocol paper10 --mode local --seed 23 --views 500 --checkpoints 100 300 500
```

Use `evaluation/checkpoint.py` to measure image quality, coverage, Chamfer distance, travel distance and timing. The gallery uses separate, scene-specific offline references. Its values describe individual seed-23 runs. Paper tables aggregate results across scenes and seeds.

| Guide in the full release | Contents |
| --- | --- |
| `docs/experiments.md` | Protocols, Replica, ablations, evaluation and PLY export |
| `docs/planner.md` | Compare retracing while coverage grows |
| `docs/inspection.md` | Check repaired surfaces from matched held-out views |
| `docs/data-and-evaluation.md` | 数据目录、相机约定、评测缓存和指标 |
| `docs/development.md` | Code layout, tests and release checks |

## Citation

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

## Acknowledgments and licenses

We thank the authors of [Active-GS](https://github.com/dmar-bonn/active-gs), [Habitat-Sim](https://github.com/facebookresearch/habitat-sim) and the [Gaussian surfel rasterizer](https://github.com/liren-jin/diff-gaussian-rasterization_2d). The rasterizer carries the Gaussian-Splatting license for non-commercial research and evaluation. The full release includes notices in `THIRD_PARTY.md` for the individual components. Scene visualizations use HSSD and HM3D under their respective dataset terms.
