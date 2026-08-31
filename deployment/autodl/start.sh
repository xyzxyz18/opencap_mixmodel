#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_ROOT="${OPENCAP_DATA_ROOT:-/root/autodl-tmp/opencap_mixmodel_data}"
WEB_ENV="${OPENCAP_WEB_ENV:-opencap-mixmodel}"
GVHMR_ENV="${OPENCAP_GVHMR_ENV:-$DATA_ROOT/envs/gvhmr}"
CONDA_BIN="${CONDA_EXE:-$(command -v conda || true)}"
HOST="${OPENCAP_WEB_HOST:-0.0.0.0}"
PORT="${OPENCAP_WEB_PORT:-6006}"
TOKEN_FILE="$DATA_ROOT/web_token"

if [[ -z "$CONDA_BIN" ]]; then
  echo "未找到 conda。" >&2
  exit 1
fi
mkdir -p "$DATA_ROOT"/{results,web_runs,logs}
if [[ ! -s "$TOKEN_FILE" ]]; then
  umask 077
  "$CONDA_BIN" run -n "$WEB_ENV" python -c 'import secrets; print(secrets.token_urlsafe(32))' > "$TOKEN_FILE"
fi

export OPENCAP_DATA_ROOT="$DATA_ROOT"
export OPENCAP_RESULTS_ROOT="$DATA_ROOT/results"
export OPENCAP_UPLOAD_ROOT="$DATA_ROOT/web_runs"
export OPENCAP_GVHMR_PYTHON="$GVHMR_ENV/bin/python"
export OPENCAP_OPENSIM_PYTHON="$($CONDA_BIN run -n "$WEB_ENV" python -c 'import sys; print(sys.executable)')"
export OPENCAP_WEB_TOKEN="$(tr -d '\r\n' < "$TOKEN_FILE")"
export GVHMR_CHECKPOINTS="${GVHMR_CHECKPOINTS:-$DATA_ROOT/gvhmr/checkpoints}"
export GVHMR_BODY_MODELS="${GVHMR_BODY_MODELS:-$DATA_ROOT/gvhmr/body_models}"
export PYTHONUNBUFFERED=1

echo "OpenCap MixModel 即将监听 $HOST:$PORT"
echo "首次访问请在 AutoDL 自定义服务地址后添加：?token=$OPENCAP_WEB_TOKEN"
echo "访问成功后浏览器会保存授权 Cookie，地址栏中的 token 将自动移除。"
exec "$CONDA_BIN" run --no-capture-output -n "$WEB_ENV" \
  python "$PROJECT_ROOT/web_server.py" --host "$HOST" --port "$PORT"
