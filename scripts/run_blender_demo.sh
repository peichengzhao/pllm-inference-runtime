#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -n "${PLLM_CONFIG:-}" ]]; then
  CONFIG_PATH="${PLLM_CONFIG}"
elif [[ -f "${ROOT}/results/live-config.toml" ]]; then
  CONFIG_PATH="${ROOT}/results/live-config.toml"
else
  CONFIG_PATH="${HOME}/.config/pllm/config.toml"
fi
export PLLM_CONFIG="${CONFIG_PATH}"

if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PYTHON="${ROOT}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON="$(command -v python3)"
else
  echo "Python was not found; create the project virtual environment first." >&2
  exit 1
fi

config_value() {
  "${PYTHON}" - "${ROOT}" "${CONFIG_PATH}" "$1" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from pllm.config import PLLMConfig

config = PLLMConfig.load(Path(sys.argv[2]).expanduser())
value = getattr(config, sys.argv[3])
print(value if value is not None else "")
PY
}

api_host="$(config_value api_host)"
api_port="$(config_value api_port)"
if [[ "${api_host}" == "0.0.0.0" || "${api_host}" == "::" ]]; then
  api_host="127.0.0.1"
fi
API_BASE="${PLLM_API_BASE:-http://${api_host}:${api_port}}"
export PLLM_API_BASE="${API_BASE}"

usage() {
  cat <<'EOF'
Usage: bash scripts/run_blender_demo.sh COMMAND

Commands:
  vllm       Start the tuned vLLM/EER/HiberCache service
  daemon     Start the PLLM daemon with the discovered config
  desktop    Open the PLLM desktop status window
  web        Open the control center and chat in the default browser
  blender    Open the discovered Blender scene with the demo profile
  monitor    Continuously print PLLM and NVIDIA GPU status
  status     Print one PLLM/vLLM health snapshot
  hibernate  Request a Level-1 hibernation
  wake       Wake the model service
EOF
}

command_name="${1:-}"
case "${command_name}" in
  vllm)
    model_path="$(config_value model_path)"
    hibercache_dir="$(config_value hibercache_dir)"
    expert_slots="$(config_value expert_slots_per_layer)"
    [[ -n "${model_path}" ]] && export MODEL_PATH="${MODEL_PATH:-${model_path}}"
    [[ -n "${hibercache_dir}" ]] \
      && export HIBERCACHE_DIR="${HIBERCACHE_DIR:-${hibercache_dir}}"
    [[ -n "${expert_slots}" ]] \
      && export PLLM_EER_SLOTS_PER_LAYER="${PLLM_EER_SLOTS_PER_LAYER:-${expert_slots}}"
    export PLLM_VLLM_GPU_MEMORY_UTILIZATION="${PLLM_VLLM_GPU_MEMORY_UTILIZATION:-0.40}"
    export PLLM_VLLM_MAX_NUM_SEQS="${PLLM_VLLM_MAX_NUM_SEQS:-1}"
    export PLLM_VLLM_ASYNC_SCHEDULING="${PLLM_VLLM_ASYNC_SCHEDULING:-0}"
    export PLLM_VLLM_ENABLE_SLEEP_MODE="${PLLM_VLLM_ENABLE_SLEEP_MODE:-1}"
    export PLLM_VLLM_ENABLE_HIBERCACHE="${PLLM_VLLM_ENABLE_HIBERCACHE:-1}"
    export PLLM_VLLM_LOAD_FORMAT="${PLLM_VLLM_LOAD_FORMAT:-safetensors}"
    cd "${ROOT}"
    exec bash scripts/run_vllm_eer.sh
    ;;
  daemon)
    cd "${ROOT}"
    exec bash scripts/run_daemon.sh
    ;;
  desktop)
    cd "${ROOT}"
    exec bash scripts/run_desktop.sh --api-base "${API_BASE}" --expanded
    ;;
  web)
    command -v xdg-open >/dev/null 2>&1 || {
      echo "xdg-open was not found." >&2
      exit 1
    }
    xdg-open "${API_BASE}/"
    xdg-open "${API_BASE}/chat"
    ;;
  blender)
    blender_bin="${PLLM_BLENDER_BIN:-$(command -v blender || true)}"
    demo_dir="${PLLM_BLENDER_DEMO_DIR:-${HOME}/blender_demo}"
    blend_file="${PLLM_BLENDER_FILE:-${demo_dir}/project/pllm_foreground_demo.blend}"
    resume_timeout="$(config_value resume_progress_timeout_seconds)"
    export PLLM_ACTION_TIMEOUT_SECONDS="${PLLM_ACTION_TIMEOUT_SECONDS:-${resume_timeout}}"
    if [[ -z "${blender_bin}" || ! -x "${blender_bin}" ]]; then
      echo "Blender was not found; set PLLM_BLENDER_BIN." >&2
      exit 1
    fi
    if [[ ! -r "${blend_file}" ]]; then
      echo "Blender scene was not found; set PLLM_BLENDER_FILE." >&2
      exit 1
    fi
    "${blender_bin}" "${blend_file}" \
      --python "${ROOT}/scripts/blender_demo_profile.py" -- demo &
    blender_pid=$!
    stop_blender() {
      trap - INT TERM
      kill -TERM "${blender_pid}" 2>/dev/null || true
      wait "${blender_pid}" 2>/dev/null || true
      exit 130
    }
    trap stop_blender INT TERM
    wait "${blender_pid}"
    ;;
  monitor)
    interval="${PLLM_DEMO_MONITOR_INTERVAL:-1}"
    while true; do
      clear
      date
      curl -fsS "${API_BASE}/api/v1/status" | "${PYTHON}" -m json.tool || true
      echo
      nvidia-smi \
        --query-compute-apps=pid,process_name,used_memory \
        --format=csv,noheader || true
      sleep "${interval}"
    done
    ;;
  status)
    curl -fsS "${API_BASE}/healthz" | "${PYTHON}" -m json.tool
    curl -fsS "${API_BASE}/api/v1/vllm" | "${PYTHON}" -m json.tool
    ;;
  hibernate|wake)
    curl -fsS -X POST "${API_BASE}/api/v1/actions" \
      -H 'Content-Type: application/json' \
      -d "{\"action\":\"${command_name}\",\"level\":1}" \
      | "${PYTHON}" -m json.tool
    ;;
  *)
    usage
    [[ -z "${command_name}" || "${command_name}" == "help" || "${command_name}" == "--help" ]]
    ;;
esac
