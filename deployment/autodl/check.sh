#!/usr/bin/env bash
set -uo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_ROOT="${OPENCAP_DATA_ROOT:-/root/autodl-tmp/opencap_mixmodel_data}"
WEB_ENV="${OPENCAP_WEB_ENV:-opencap-mixmodel}"
GVHMR_ENV="${OPENCAP_GVHMR_ENV:-$DATA_ROOT/envs/gvhmr}"
CONDA_BIN="${CONDA_EXE:-$(command -v conda || true)}"
export GVHMR_CHECKPOINTS="${GVHMR_CHECKPOINTS:-$DATA_ROOT/gvhmr/checkpoints}"
export GVHMR_BODY_MODELS="${GVHMR_BODY_MODELS:-$DATA_ROOT/gvhmr/body_models}"
failures=0

ok() { echo "[OK] $1"; }
bad() { echo "[缺失] $1"; failures=$((failures + 1)); }
warn() { echo "[提示] $1"; }

if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then ok "NVIDIA GPU/驱动"; else bad "NVIDIA GPU/驱动"; fi
if [[ -n "$CONDA_BIN" ]] && "$CONDA_BIN" run -n "$WEB_ENV" python -c 'import torch, opensim, mmcv, mmpose; assert torch.cuda.is_available()' >/dev/null 2>&1; then
  ok "WHAM/OpenCap/OpenSim Python 环境"
else
  bad "WHAM/OpenCap/OpenSim Python 环境或 CUDA"
fi
if [[ -x "$GVHMR_ENV/bin/python" ]] && "$GVHMR_ENV/bin/python" -c 'import torch, gvhmr; assert torch.cuda.is_available()' >/dev/null 2>&1; then
  ok "GVHMR CUDA 环境"
else
  bad "GVHMR CUDA 环境"
fi
if [[ -x "$GVHMR_ENV/bin/gvhmr" ]]; then
  "$GVHMR_ENV/bin/gvhmr" info || warn "GVHMR info 报告仍有缺失资源"
fi

required_project_files=(
  "web_server.py"
  "gvhmr_pipeline.py"
  "utils/opensim/Model/finalmodel/Gait2354_MoBL_ARMS_FullBody.osim"
  "utils/opensim/Model/Gait2354_MoBL_ARMS_FullBody_markers_SMPL.xml"
  "utils/opensim/IK/Setup_IK_Gait2354_MoBL_ARMS_FullBody_SMPL.xml"
)
for relative in "${required_project_files[@]}"; do
  [[ -f "$PROJECT_ROOT/$relative" ]] || bad "项目文件 $relative"
done
[[ -d "$PROJECT_ROOT/camera_intrinsics" ]] && ok "相机内参" || bad "相机内参"

if [[ -f "$PROJECT_ROOT/WHAM/checkpoints/wham_vit_w_3dpw.pth.tar" ]]; then
  ok "WHAM checkpoint"
else
  warn "WHAM checkpoint 未找到；GVHMR 可运行，但 WHAM 流程暂不可用"
fi
if [[ -f "$PROJECT_ROOT/WHAM/dataset/body_models/smpl/SMPL_NEUTRAL.pkl" ]]; then
  ok "WHAM SMPL 模型"
else
  warn "WHAM SMPL 模型未找到；运行 WHAM/fetch_demo_data.sh"
fi

mkdir -p "$DATA_ROOT"/{results,web_runs,logs}
[[ -w "$DATA_ROOT/results" && -w "$DATA_ROOT/web_runs" ]] && ok "数据盘可写" || bad "数据盘不可写"

if (( failures )); then
  echo "环境检查失败：$failures 个必需项缺失。" >&2
  exit 1
fi
echo "环境检查通过。带 [提示] 的项只影响对应的可选流程。"
