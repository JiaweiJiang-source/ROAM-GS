# Installation

The collector runs on x86-64 Linux and an NVIDIA GPU. Its experiment environment used Ubuntu 22.04, a GeForce RTX 4090, NVIDIA driver 535.183.01, Python 3.9.25, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124, CUDA compiler 12.4.99, GCC 11.2 and CMake 3.22.1. Habitat-Sim 0.2.4 was built with Bullet and headless EGL. The renderer imports the compiled `diff_gaussian_rasterization_2d._C` extension.

## Prepare the host

Install a working NVIDIA driver, the NVIDIA EGL runtime, a CUDA 12.4 **development toolkit** containing `nvcc`, and Conda. The following system packages cover the build tools and EGL headers on Ubuntu 22.04.

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake git pkg-config \
  libjpeg-dev libglm-dev libgl1-mesa-dev libegl1-mesa-dev \
  mesa-utils xorg-dev freeglut3-dev ffmpeg
nvidia-smi
```

## Create the environment

Run from the repository root. Set `CUDA_HOME` to the installed toolkit if its compiler is outside `PATH`. For example, a CUDA runfile installation commonly uses `/usr/local/cuda-12.4`.

```bash
conda env create -f environment.yml
conda activate roam-gs
export PYTHONNOUSERSITE=1
# Set this when nvcc is outside PATH, replacing the path for your installation.
# export CUDA_HOME=/usr/local/cuda-12.4
bash scripts/install_dependencies.sh
```

The YAML pins direct Python dependencies against the experiment environment. The script checks out Habitat-Sim and the rasterizer at their recorded revisions, fetches Habitat's submodules, applies the integer-header fixes used by the experiment build, then compiles both modules against the active environment. It prints the temporary build directory so a failed compilation can be inspected. Set `MAX_JOBS=2` before running it on memory-constrained hosts. On a build host without a visible GPU, set PyTorch's `TORCH_CUDA_ARCH_LIST` for the deployment GPU, for example `8.9` for an RTX 4090.

## Check the installation

```bash
python - <<'PY'
import torch
import habitat_sim
import open3d
from diff_gaussian_rasterization_2d import _C

assert torch.cuda.is_available(), "Check NVIDIA GPU visibility and driver access."
assert habitat_sim.built_with_bullet
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
print(habitat_sim.__version__, open3d.__version__, _C.__file__)
PY
python run.py --help
```

Use a fresh environment to avoid mixing multiple packages that provide `cv2`. This project specifies `opencv-python==4.6.0.66`. Check `python -m pip check` and `python -c "import cv2; print(cv2.__version__)"` if an existing environment behaves differently.

The import check verifies CUDA access and binary imports. To exercise EGL and the collector, run the scene command in the top-level README with a locally installed scene. Image evaluation with LPIPS initializes the torchvision AlexNet weights on first use and can use a prepopulated `TORCH_HOME` for offline evaluation.
