#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_ROOT="${OPENCAP_DATA_ROOT:-/root/autodl-tmp/opencap_mixmodel_data}"
WEB_ENV="${OPENCAP_WEB_ENV:-opencap-mixmodel}"
GVHMR_ENV="${OPENCAP_GVHMR_ENV:-$DATA_ROOT/envs/gvhmr}"
GVHMR_CUDA_EXTRA="${GVHMR_CUDA_EXTRA:-cu124}"
CONDA_BIN="${CONDA_EXE:-$(command -v conda || true)}"
export GVHMR_CHECKPOINTS="${GVHMR_CHECKPOINTS:-$DATA_ROOT/gvhmr/checkpoints}"
export GVHMR_BODY_MODELS="${GVHMR_BODY_MODELS:-$DATA_ROOT/gvhmr/body_models}"

if [[ -z "$CONDA_BIN" ]]; then
  echo "未找到 conda；请选择带 Miniconda/Anaconda 的 AutoDL 镜像。" >&2
  exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "未找到 nvidia-smi；请确认实例以 GPU 模式开机。" >&2
  exit 1
fi
if ! python3 -c 'import sys; raise SystemExit(sys.version_info < (3, 10))'; then
  echo "系统 python3 必须为 3.10+，用于独立 GVHMR 环境；推荐 Ubuntu 22.04。" >&2
  exit 1
fi

mkdir -p "$DATA_ROOT"/{results,web_runs,logs,envs} "$GVHMR_CHECKPOINTS" "$GVHMR_BODY_MODELS"
mkdir -p "$DATA_ROOT/wham/checkpoints" "$DATA_ROOT/wham/dataset"
if [[ ! -e "$PROJECT_ROOT/WHAM/checkpoints" ]]; then
  ln -s "$DATA_ROOT/wham/checkpoints" "$PROJECT_ROOT/WHAM/checkpoints"
fi
if [[ ! -e "$PROJECT_ROOT/WHAM/dataset" ]]; then
  ln -s "$DATA_ROOT/wham/dataset" "$PROJECT_ROOT/WHAM/dataset"
fi
git -C "$PROJECT_ROOT" submodule update --init --recursive

apt-get update
apt-get install -y --no-install-recommends \
  build-essential curl ffmpeg git git-lfs python3-venv unzip wget libgl1 libglib2.0-0 \
  libsm6 libxext6 libxrender1 libglu1-mesa

if ! "$CONDA_BIN" env list | awk '{print $1}' | grep -Fxq "$WEB_ENV"; then
  "$CONDA_BIN" create -n "$WEB_ENV" python=3.9 -y
fi

"$CONDA_BIN" run -n "$WEB_ENV" python -m pip install --upgrade pip setuptools wheel
"$CONDA_BIN" run -n "$WEB_ENV" python -m pip install \
  torch==2.1.2+cu118 torchvision==0.16.2+cu118 torchaudio==2.1.2+cu118 \
  --index-url https://download.pytorch.org/whl/cu118
"$CONDA_BIN" install -n "$WEB_ENV" -y -c opensim-org opensim=4.4=py39np121
"$CONDA_BIN" run -n "$WEB_ENV" python -m pip install openmim
"$CONDA_BIN" run -n "$WEB_ENV" mim install "mmcv-full==1.7.2"
"$CONDA_BIN" run -n "$WEB_ENV" python -m pip install "chumpy==0.70" --no-build-isolation
"$CONDA_BIN" run -n "$WEB_ENV" python -m pip install -r "$PROJECT_ROOT/installation/requirements_slim.txt"
"$CONDA_BIN" run -n "$WEB_ENV" python -m pip install "numpy==1.21.6" "pandas==2.0.3"
"$CONDA_BIN" run -n "$WEB_ENV" python -m pip install -v -e "$PROJECT_ROOT/WHAM/third-party/ViTPose"
"$CONDA_BIN" run -n "$WEB_ENV" python -m pip install -e "$PROJECT_ROOT/slahmr"

if [[ ! -x "$GVHMR_ENV/bin/python" ]]; then
  python3 -m venv "$GVHMR_ENV"
fi
"$GVHMR_ENV/bin/python" -m pip install --upgrade pip
"$GVHMR_ENV/bin/python" -m pip install "gvhmr[preproc,$GVHMR_CUDA_EXTRA]"
"$GVHMR_ENV/bin/gvhmr" download

"$CONDA_BIN" run -n "$WEB_ENV" python "$PROJECT_ROOT/installation/setup_camera_intrinsics.py"

echo
echo "基础环境安装完成。接下来必须完成授权模型下载："
echo "  GVHMR_CHECKPOINTS=$GVHMR_CHECKPOINTS GVHMR_BODY_MODELS=$GVHMR_BODY_MODELS $GVHMR_ENV/bin/gvhmr auth smpl"
echo "并为 WHAM 执行："
echo "  conda activate $WEB_ENV"
echo "  cd $PROJECT_ROOT/WHAM && bash fetch_demo_data.sh"
echo "完成后运行 deployment/autodl/check.sh，再运行 deployment/autodl/start.sh。"
