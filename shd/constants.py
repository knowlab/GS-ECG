"""Project-wide constants shared across all modules."""

LABEL_COLUMNS = [
    "lvef_lte_45_flag",
    "lvwt_gte_13_flag",
    "aortic_stenosis_moderate_or_greater_flag",
    "aortic_regurgitation_moderate_or_greater_flag",
    "mitral_regurgitation_moderate_or_greater_flag",
    "tricuspid_regurgitation_moderate_or_greater_flag",
    "pulmonary_regurgitation_moderate_or_greater_flag",
    "rv_systolic_dysfunction_moderate_or_greater_flag",
    "pericardial_effusion_moderate_large_flag",
    "tr_max_gte_32_flag",
    "shd_moderate_or_greater_flag",
]

NUM_LABELS = len(LABEL_COLUMNS)
TABULAR_COLUMNS = (
    "sex",
    "ventricular_rate",
    "pr_interval",
    "qrs_duration",
    "qt_corrected",
    "age_at_ecg",
)
NUM_TABULAR_FEATURES = len(TABULAR_COLUMNS)
SHD_LABEL = "shd_moderate_or_greater_flag"
SHD_LABEL_IDX = LABEL_COLUMNS.index(SHD_LABEL)
