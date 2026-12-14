"""Shared invariants, test-seal assertions, GPU selector, and path helpers for core_fig_ade."""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shd.constants import LABEL_COLUMNS, SHD_LABEL_IDX, TABULAR_COLUMNS  # noqa: E402
from shd.data.test_guard import verify_test_locks  # noqa: E402
from shd.utils.paths import get_path  # noqa: E402

PYTHON_BIN = sys.executable
EXPECTED_TEST_LOG_SHA256 = "47c352361033dad0589513a7308025da370d547caaaea06a64d769afa612dc51"
EXPECTED_TEST_LOG_LINES = 16

SHORT_LABELS = ("LVEF", "LVWT", "AS", "AR", "MR", "TR", "PR", "RV", "EFF", "TRV", "SHD")
K = len(LABEL_COLUMNS)
EN_TO_11_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11]
MUSE_UV_PER_UNIT = 4.88

RUNS_ROOT = get_path("checkpoints", "mimic_iv_ext_shd") / "core_fig_ade"
REPORTS_ROOT = PROJECT_ROOT / "results" / "what_mechanisms"

CONCEPT_ORDER = (
    "voltage_hypertrophy",
    "rhythm_af_flutter",
    "pacing",
    "conduction_bbb_fasc",
    "infarct_stt",
    "pericarditis_ste",
    "age_sex",
)

CONCEPT_DISPLAY = {
    "voltage_hypertrophy": "Voltage / hypertrophy\n(absolute µV / LVH)",
    "rhythm_af_flutter": "Rhythm\n(AF / flutter)",
    "pacing": "Pacing",
    "conduction_bbb_fasc": "Conduction\n(BBB / fascicular)",
    "infarct_stt": "Infarct / ST-T",
    "pericarditis_ste": "Pericarditis /\nST elevation",
    "age_sex": "Age / sex\n(both models read it)",
}

# Pre-specified clinically paired target labels per concept (exploratory)
CONCEPT_CLINICAL_TARGETS = {
    "voltage_hypertrophy": ["LVWT"],
    "rhythm_af_flutter": ["TR", "MR"],
    "pacing": ["TR", "LVEF", "SHD"],
    "conduction_bbb_fasc": ["LVEF", "RV"],
    "infarct_stt": ["LVEF"],
    "pericarditis_ste": ["EFF", "SHD"],
    "age_sex": ["SHD"],
}


def assert_no_test_path(path: Path | str) -> None:
    p = Path(path)
    if "test" in p.name.lower():
        raise PermissionError(f"STRICT TEST SEAL BLOCKED ACCESS: {p}")


def assert_test_seal() -> None:
    locks_dir = get_path("checkpoints", "governance_locks")
    verify_test_locks(locks_dir)
    log_path = locks_dir / "TEST_ACCESS_LOG.jsonl"
    raw = log_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    n_lines = len(raw.decode("utf-8").splitlines())
    if sha != EXPECTED_TEST_LOG_SHA256 or n_lines != EXPECTED_TEST_LOG_LINES:
        raise RuntimeError(
            f"TEST_ACCESS_LOG.jsonl integrity breach! "
            f"Expected sha={EXPECTED_TEST_LOG_SHA256} ({EXPECTED_TEST_LOG_LINES} lines), "
            f"got sha={sha} ({n_lines} lines)."
        )


def pick_available_gpus(min_free_mib: int = 14000, max_gpus: int = 3) -> list[str]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    cands: list[tuple[int, int, str]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        idx, free_mb, util = parts[0], int(parts[1]), int(parts[2])
        if free_mb >= min_free_mib:
            cands.append((util, -free_mb, idx))
    cands.sort()
    chosen = [idx for _, _, idx in cands[:max_gpus]]
    if not chosen:
        raise RuntimeError(f"No GPUs meet min_free_mib={min_free_mib}. Raw nvidia-smi:\n{out}")
    return chosen


def logit_clip(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    arr = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(arr / (1.0 - arr))


def expit_safe(z: np.ndarray) -> np.ndarray:
    z64 = np.clip(np.asarray(z, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z64))


def logit_equal_fusion(p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
    return expit_safe(0.5 * logit_clip(p_a) + 0.5 * logit_clip(p_b)).astype(np.float32)
