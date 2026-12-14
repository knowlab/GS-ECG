#!/usr/bin/env bash
# Wire read-only datasets, pretrained ECGFounder weights, checkpoints, and governance
# locks into GS-ECG via symbolic links.
#
# Usage:
#   1) Precomputed server workspace (default):
#        bash scripts/setup_symlinks.sh
#   2) Public from-scratch reproduction (online downloads only; creates local output dirs):
#        bash scripts/setup_symlinks.sh --from-scratch
#
# All source paths can be overridden via environment variables before running.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="precomputed"
if [[ "${1:-}" == "--from-scratch" ]]; then
  MODE="from-scratch"
elif [[ -n "${1:-}" ]]; then
  echo "Usage: bash scripts/setup_symlinks.sh [--from-scratch]" >&2
  exit 2
fi

# 1. Publicly downloadable raw PhysioNet & EchoNext-Mini inputs (read-only)
MIMIC_IV_ECHO_RAW="${MIMIC_IV_ECHO_RAW:-/pair/jiacong/data/physionet.org/files/mimic-iv-echo}"
MIMIC_IV_ECG_RAW="${MIMIC_IV_ECG_RAW:-/pair/jiacong/data/physionet.org/files/mimic-iv-ecg}"
MIMIC_IV_HOSP_RAW="${MIMIC_IV_HOSP_RAW:-/pair/jiacong/data/physionet.org/files/mimic-iv-2.2/hosp}"
ECHONEXT_MINI_RAW="${ECHONEXT_MINI_RAW:-/pair/jiacong/data/physionet.org/files/echonext/1.1.1}"

# 2. Pretrained 12-lead ECGFounder weights (downloadable from Hugging Face: PKUDigitalHealth/ECGFounder)
ECGFOUNDER_PRETRAINED_DIR="${ECGFOUNDER_PRETRAINED_DIR:-/data2/jiacong_working/ecg-levf-v3/pretrained_weights/checkpoints/ecgfounder}"

# 3. Precomputed processed datasets, trained checkpoints, and governance locks (default mode only)
MIMIC_IV_EXT_SHD_TABLES="${MIMIC_IV_EXT_SHD_TABLES:-/data2/jiacong_working/mimic-shd-v6/outputs_v2}"
MIMIC_IV_EXT_SHD_SPLITS="${MIMIC_IV_EXT_SHD_SPLITS:-/data2/jiacong_working/mimic-shd-v6/split_outputs_v2}"
MIMIC_IV_EXT_SHD_MANIFESTS="${MIMIC_IV_EXT_SHD_MANIFESTS:-/data2/jiacong_working/mimic-shd-v6/manifests_v2}"
ECHONEXT_MINI_PROCESSED="${ECHONEXT_MINI_PROCESSED:-/data2/jiacong_working/mimic-shd-v6/external/echonext_v5/mini_data}"
MIMIC_IV_EXT_SHD_CHECKPOINTS="${MIMIC_IV_EXT_SHD_CHECKPOINTS:-/data2/jiacong_working/mimic-shd-v6/runs_v2}"
ECHONEXT_MINI_CHECKPOINTS="${ECHONEXT_MINI_CHECKPOINTS:-/data2/jiacong_working/mimic-shd-v6/external/echonext_v5/trained_runs}"
ECHONEXT_MINI_RELEASED_REF="${ECHONEXT_MINI_RELEASED_REF:-/data2/jiacong_working/mimic-shd-v6/external/echonext_v5/official_reference}"
GOVERNANCE_LOCKS="${GOVERNANCE_LOCKS:-/data2/jiacong_working/mimic-shd-v6/locks}"

link_target() {
  local target="$1"
  local link_path="$2"
  if [[ ! -e "${target}" ]]; then
    echo "[ERROR] Symlink target does not exist: ${target}" >&2
    exit 1
  fi
  ln -sfn "${target}" "${link_path}"
  echo "[OK] ${link_path#${REPO_ROOT}/} -> ${target}"
}

mkdir -p \
  "${REPO_ROOT}/data/raw" \
  "${REPO_ROOT}/data/processed/mimic_iv_ext_shd" \
  "${REPO_ROOT}/checkpoints"

link_target "${MIMIC_IV_ECHO_RAW}" "${REPO_ROOT}/data/raw/mimic_iv_echo"
link_target "${MIMIC_IV_ECG_RAW}" "${REPO_ROOT}/data/raw/mimic_iv_ecg"
link_target "${MIMIC_IV_HOSP_RAW}" "${REPO_ROOT}/data/raw/mimic_iv_hosp"
link_target "${ECHONEXT_MINI_RAW}" "${REPO_ROOT}/data/raw/echonext_mini"

if [[ "${MODE}" == "from-scratch" ]]; then
  # PhysioNet EchoNext 1.1.1 ships EchoNext_{train,val,test}_*.npy and metadata directly.
  link_target "${ECHONEXT_MINI_RAW}" "${REPO_ROOT}/data/processed/echonext_mini"
  if [[ -e "${ECGFOUNDER_PRETRAINED_DIR}" ]]; then
    link_target "${ECGFOUNDER_PRETRAINED_DIR}" "${REPO_ROOT}/checkpoints/ecgfounder_pretrained"
  else
    mkdir -p "${REPO_ROOT}/checkpoints/ecgfounder_pretrained"
    echo "[INFO] Created empty checkpoints/ecgfounder_pretrained (download 12_lead_ECGFounder.pth or allow Hugging Face auto-download)."
  fi
  mkdir -p \
    "${REPO_ROOT}/data/processed/mimic_iv_ext_shd/tables" \
    "${REPO_ROOT}/data/processed/mimic_iv_ext_shd/splits" \
    "${REPO_ROOT}/data/processed/mimic_iv_ext_shd/manifests" \
    "${REPO_ROOT}/checkpoints/mimic_iv_ext_shd" \
    "${REPO_ROOT}/checkpoints/echonext_mini" \
    "${REPO_ROOT}/checkpoints/echonext_mini_released" \
    "${REPO_ROOT}/checkpoints/governance_locks"
  echo "From-scratch workspace initialized under ${REPO_ROOT}."
  exit 0
fi

link_target "${MIMIC_IV_EXT_SHD_TABLES}" "${REPO_ROOT}/data/processed/mimic_iv_ext_shd/tables"
link_target "${MIMIC_IV_EXT_SHD_SPLITS}" "${REPO_ROOT}/data/processed/mimic_iv_ext_shd/splits"
link_target "${MIMIC_IV_EXT_SHD_MANIFESTS}" "${REPO_ROOT}/data/processed/mimic_iv_ext_shd/manifests"
link_target "${ECHONEXT_MINI_PROCESSED}" "${REPO_ROOT}/data/processed/echonext_mini"

link_target "${ECGFOUNDER_PRETRAINED_DIR}" "${REPO_ROOT}/checkpoints/ecgfounder_pretrained"
link_target "${MIMIC_IV_EXT_SHD_CHECKPOINTS}" "${REPO_ROOT}/checkpoints/mimic_iv_ext_shd"
link_target "${ECHONEXT_MINI_CHECKPOINTS}" "${REPO_ROOT}/checkpoints/echonext_mini"
link_target "${ECHONEXT_MINI_RELEASED_REF}" "${REPO_ROOT}/checkpoints/echonext_mini_released"
link_target "${GOVERNANCE_LOCKS}" "${REPO_ROOT}/checkpoints/governance_locks"

echo "All 13 symbolic links wired cleanly under ${REPO_ROOT}."
