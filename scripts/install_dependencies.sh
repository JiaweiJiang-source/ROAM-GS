#!/usr/bin/env bash
set -euo pipefail

python - <<'PY'
import sys
import torch

if sys.version_info[:2] != (3, 9) or torch.__version__ != "2.6.0+cu124":
    raise SystemExit("Activate the environment created from environment.yml before building.")
PY

if [[ -z "${CUDA_HOME:-}" ]]; then
    nvcc_path=$(command -v nvcc || true)
    if [[ -z "$nvcc_path" ]]; then
        echo "Set CUDA_HOME to the root of a full CUDA 12.4 toolkit containing bin/nvcc." >&2
        exit 1
    fi
    CUDA_HOME=$(dirname "$(dirname "$(readlink -f "$nvcc_path")")")
fi
export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"
if ! "$CUDA_HOME/bin/nvcc" --version | grep -Eq 'release 12\.4,'; then
    echo "A CUDA 12.4 development toolkit is required by the cu124 environment." >&2
    exit 1
fi

build_root=$(mktemp -d "${TMPDIR:-/tmp}/roamgs-deps.XXXXXXXX")
echo "Building native dependencies in $build_root"
export MAX_JOBS="${MAX_JOBS:-4}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$MAX_JOBS}"

habitat="$build_root/habitat-sim"
rasterizer="$build_root/rasterizer"
git clone --no-checkout https://github.com/liren-jin/habitat-sim.git "$habitat"
git -C "$habitat" checkout --detach 3023da6e8617a3b676b3e9f8845788631f8377d5
git -C "$habitat" submodule update --init --recursive
git clone --no-checkout https://github.com/liren-jin/diff-gaussian-rasterization_2d.git "$rasterizer"
git -C "$rasterizer" checkout --detach 53be5e91b2d81081ae0829d5b5c16d47b98293fb

# Older dependency headers use fixed-width integers without including <cstdint>.
for header in \
    "$habitat"/src/deps/corrade/src/Corrade/Containers/EnumSet.h \
    "$habitat"/src/deps/corrade/src/Corrade/Utility/{ConfigurationValue.h,Debug.cpp,Debug.h,FileWatcher.cpp,FileWatcher.h,Format.h} \
    "$habitat"/src/deps/openexr/src/lib/OpenEXR/{ImfDeepTiledInputFile.h,ImfDeepTiledInputPart.h,ImfDeepTiledOutputFile.h,ImfDeepTiledOutputPart.h,ImfTiledMisc.h}
do
    sed -i '1i#include <cstdint>' "$header"
done
sed -i '/^#include <cuda_runtime_api.h>$/a#include <cstdint>' "$rasterizer/cuda_rasterizer/rasterizer_impl.h"

(
    cd "$habitat"
    python -m pip install -r requirements.txt
    python setup.py install --headless --bullet --no-update-submodules
)
python -m pip install --no-build-isolation --no-deps "$rasterizer"

python - <<'PY'
import torch
import habitat_sim
from diff_gaussian_rasterization_2d import _C

assert habitat_sim.built_with_bullet, "The simulator was compiled without Bullet."
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
print("Habitat-Sim", habitat_sim.__version__, "Bullet enabled")
print("Built rasterizer:", _C.__file__)
PY
