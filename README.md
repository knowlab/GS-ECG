# GS-ECG: A Generalist–Specialist Approach to Structural Heart Disease Detection from Electrocardiograms

This repository provides the official code, cohort-construction pipeline, configuration files, provenance manifests, and direct aggregate numerical results for **GS-ECG**, a generalist–specialist evaluation and deployment framework for detecting echocardiography-defined structural heart disease (SHD) from routine 12-lead electrocardiograms (ECGs).

Evaluated across **86,976 patients** from two independent health systems — **MIMIC-IV-Ext-SHD** (50,690 patients; 206,069 model-ready split ECGs across 10 component findings plus composite SHD) and the **EchoNext-Mini Dataset** (36,286 patients; 82,543 ECGs across 11 component findings plus composite SHD) — **GS-ECG** organizes foundation-model adaptation around three practical questions:

1. **When** a compact specialist (`DGRNet`, `S`) is needed alongside an ECG foundation model (`ECGFounder`, `G`), mapped across six labelled patient budgets ($n \in \{100, 300, 1{,}000, 3{,}000, 10{,}000, \text{Full}\}$) with specialist-over-generalist crossovers ($n^*$) and Welch–Satterthwaite 95% $t$-intervals.
2. **What** each model family contributes across individual echocardiographic findings, separating preserved physical ECG amplitude (microvolts, $\mu\mathrm{V}$) for left ventricular wall thickness from incremental conditional likelihood ($\Delta 2\Delta\mathrm{LL}$) across findings against an independently seeded second specialist control (`S'`).
3. **Which** strategy to deploy across clinical settings, combining a validation-derived finding-by-budget lookup, bidirectional cross-system transfer (`MIMIC-IV-Ext-SHD` $\leftrightarrow$ `EchoNext-Mini`), low-shot target-site logit-intercept recalibration ($n = 100$–$300$), fixed-capacity referral triage, probability calibration, and a pathology audit of missed Low-tier cases.

---

## 1. Model Nomenclature

All configurations, scripts, manifests, and result tables follow the exact terminology of the manuscript:

| Manuscript Name | Short Symbol | Description | Inference Compute (GFLOPs / ECG) |
| :--- | :--- | :--- | ---: |
| **GS-ECG** | — | Overall **When / What / Which** evaluation and deployment framework | — |
| **ECGFounder-Frozen** | `G` | Frozen 30.7M-parameter pretrained 12-lead `ECGFounder` backbone with trainable task modules (`0.80M` trained parameters); applies within-record z-scoring | `2.36` |
| **ECGFounder-FT** | `FT` | Full end-to-end fine-tuning of `ECGFounder` (`31.5M` trained parameters; validation-selected backbone LR `1e-4`, EMA `0.995`) | `2.36` |
| **DGRNet** | `S` | Compact Dilated Gated Residual Network specialist trained from random initialization (`0.73M` trained parameters; `0.26M` backbone) preserving absolute ECG voltage | `0.27` |
| **DGRNet×2** | `S×2` | Matched same-family two-seed specialist ensemble across distinct seed pairs `(2026,2027)`, `(2026,2028)`, `(2027,2028)` | `0.54` |
| **G×2** | `G×2` | Symmetric two-head frozen generalist ensemble trained from distinct random seeds in label-budget scaling analyses | `4.72` |
| **G+S fusion** | `G+S` | Decoupled probability-level combination of `G` and `S` with label-wise Platt calibration ($\gamma_{b,j}, \beta_{b,j}$) and fusion weights ($\alpha_j$) fitted on held-out $\mathcal{D}_{\mathrm{fusion}}$ | `2.63` |
| **Equal-logit G+S** | `(G+S)_eq` | Parameter-free equal-logit combination $\sigma(0.5\,\mathrm{logit}\,p_{\mathrm{G}} + 0.5\,\mathrm{logit}\,p_{\mathrm{S}})$ requiring no $\mathcal{D}_{\mathrm{fusion}}$ labels | `2.63` |
| **DGRNet without dilation** | — | Architectural control setting all four residual block dilation rates to $d_r = 1$ (matched parameters) | `0.27` |
| **DGRNet + within-record z-scoring** | — | Single-factor preprocessing ablation applying within-record z-scoring to `DGRNet` | `0.27` |
| **DGRNet + ranking loss** | — | Single-factor objective ablation adding `+0.1` pairwise ranking loss to `DGRNet` | `0.27` |
| **Randomly initialized ECGFounder** | — | Same 31.5M-parameter `ECGFounder` (`Net1D`) architecture trained from random initialization with independent validation LR/EMA search (`1e-3`, EMA `0.995`) | `2.36` |
| **EchoNext-Mini Model** | — | Compact ResNet1D external reference model (retrained across 3 seeds on `MIMIC-IV-Ext-SHD`; authors' released checkpoint on `EchoNext-Mini`) | `0.27` |
| **Single-modality baselines** | — | Tabular-only (`Logistic regression`, `XGBoost`, `Multilayer perceptron`) and waveform-only (`CNN1D`, `CRNN`, `Transformer`) reference baselines | `0.00`–`0.49` |

---

## 2. Repository Layout

All source code, model configurations, aggregate provenance manifests, direct per-seed evaluation summaries, training histories, fitted `G+S fusion` / `DGRNet×2` calibration-and-fusion JSON models, and manuscript tables are tracked directly in Git. Large binary model weights (`.pt`, `.pth`), patient-level NumPy arrays (`.npy`, `.npz`), and credentialed PhysioNet datasets remain strictly git-ignored and are mounted read-only via symbolic links.

```text
GS-ECG/
├── checkpoints/                          # [git-ignored symlinks] Large weights, caches & live governance locks
│   ├── ecgfounder_pretrained/            #   -> 12_lead_ECGFounder.pth pretrained weights
│   ├── mimic_iv_ext_shd/                 #   -> MIMIC-IV-Ext-SHD .pt checkpoints & prediction caches
│   ├── echonext_mini/                    #   -> EchoNext-Mini .pt checkpoints & prediction caches
│   ├── echonext_mini_released/           #   -> Released EchoNext-Mini Model reference predictions
│   └── governance_locks/                 #   -> Read-only live test-access locks & TEST_ACCESS_LOG.jsonl
├── configs/                              # Repository-relative paths, model YAMLs & locked training recipes
│   ├── paths.yaml                        #   Canonical repo-relative path registry
│   ├── base.yaml                         #   Shared baseline defaults
│   ├── baselines/                        #   Reference single-modality & EchoNext-Mini Model YAML configs
│   ├── models/                           #   17 manuscript model, ablation, and fusion YAML specifications
│   └── recipes/                          #   Locked seed-2026 JSON recipes (mimic_iv_ext_shd/, echonext_mini/)
├── data/                                 # [git-ignored symlinks] Raw & processed patient-level datasets
│   ├── raw/                              #   -> mimic_iv_echo, mimic_iv_ecg, mimic_iv_hosp, echonext_mini
│   └── processed/                        #   -> mimic_iv_ext_shd/{tables,splits,manifests}, echonext_mini
├── data_processing/                      # Cohort construction, pure-Python WFDB reader & harmonization
│   ├── wfdb_io.py                        #   Self-contained pure-Python WFDB format-16 .hea/.dat parser
│   ├── build_mimic_iv_ext_shd_tables.py  #   ECG/TTE filtering, prosthetic exclusion & nearest-TTE linkage
│   ├── build_mimic_iv_ext_shd_splits.py  #   70/15/15 patient-disjoint splits & waveform/tabular packaging
│   ├── verify_mimic_iv_ext_shd_build.py  #   Non-test integrity verifier (split disjointness & SHA256s)
│   └── harmonize_echonext_mini.py        #   EchoNext-Mini 250->500 Hz ADC-to-uV harmonization utilities
├── ECGFounder/                           # Upstream 12-lead ECGFounder Net1D backbone source & LICENSE
├── echonext_mini_baselines/              # Reference single-modality baseline definitions for EchoNext-Mini
├── figures/                              # Final publication PNGs for Main Figs. 1-8 & Supp. Figs. S1-S2
├── manifests/                            # Aggregate build provenance, standardization stats & lock records
├── plotting/                             # Locked-test figure generation scripts (outputs -> results/figures_rendered/)
├── results/                              # All aggregate manuscript tables & direct non-weight run outputs
│   ├── cohort_construction/              #   Table 1, Fig. 7, Supp Tables S13-S14
│   ├── full_scale_benchmark/             #   Fig. 2, Supp Tables S1-S6 & S15-S16 + fitted_fusion_models/ + per_seed_runs/
│   ├── when_label_budget_scaling/        #   Fig. 3, Table 2, Supp Table S17 (pre-test validation)
│   ├── what_mechanisms/                  #   Fig. 4, Table 3, Supp Fig. S1, Supp Table S7 (pre-test validation)
│   ├── which_deployment_and_transfer/    #   Fig. 5, Table 4, Supp Table S8 (locked transfer/sensitivity & val recal)
│   ├── locked_test_when_what_which/      #   Post-v1-frozen single locked-test When/What/Which results & Val-vs-Test comparison
│   └── referral_triage_and_calibration/  #   Fig. 6, Supp Fig. S2, Supp Tables S9-S12
├── scripts/                              # Training, calibration, locking, inference & When/What/Which analyses
│   ├── setup_symlinks.sh                 #   Reproducible symlink wiring script for data/ and checkpoints/
│   ├── run_locked_test_evaluation_once.py #  Tag-gated single locked-test evaluation CLI entrypoint
│   ├── evaluate_locked_test_when_what_which.py # Full 7-block When/What/Which locked-test inference & statistics
│   ├── compare_validation_vs_locked_test.py # Side-by-side validation vs locked-test claim comparison builder
│   ├── when_label_budget_scaling/        #   6-budget scaling, cached generalist & early-stopping audit scripts
│   ├── what_mechanisms/                  #   Voltage restoration, Spearman overlap, excess deviance & 11x7 matrix
│   ├── what_concept_stratification/      #   ECG-concept stratification & diagnostic semantic probe scripts
│   ├── what_waveform_only_control/       #   Symmetric structured-covariate removal validation controls
│   └── which_deployment_and_transfer/    #   Target-site recalibration, EchoNext scaling & allocation scripts
├── shd/                                  # Core Python package (models, datasets, losses, guards, statistics)
│   ├── constants.py                      #   Canonical 11 MIMIC-IV-Ext-SHD targets & 6 structured covariates
│   ├── data/                             #   Bounded readers, patient subsampling & test_guard.py
│   ├── experiments/                      #   Calibration, probability fusion & multi-seed evaluation utilities
│   ├── models/                           #   DGRNet, ECGFounder wrapper, ResNet1D/EchoNext-Mini & baselines
│   ├── protocol/                         #   Unified training datasets, model recipes & joint bootstrap CIs
│   ├── training/                         #   Losses (BCE + pairwise ranking), metrics, EMA & RunAudit
│   └── utils/                            #   Canonical paths.yaml loader & JSON/checkpoint I/O
├── environment.yml                       # Conda environment specification (Python 3.11 / PyTorch 2.11)
└── requirements.txt                      # Core pip package list
```

---

## 3. Environment Setup

Experiments were run on Linux (Ubuntu 24.04) with **Python 3.11**, **PyTorch 2.11.0** (CUDA 12.8), **NumPy**, **SciPy**, **scikit-learn**, **pandas**, **XGBoost**, and **matplotlib**.

```bash
conda env create -f environment.yml
conda activate gs-ecg
```

Alternatively, install the core packages into an existing Python 3.11 + PyTorch 2.11 environment:

```bash
pip install -r requirements.txt
```

> **Note on WFDB waveform parsing:** `wfdb` is intentionally **not** required. `data_processing/wfdb_io.py` implements a self-contained, pure-Python/NumPy parser for standard 12-lead WFDB format-16 `.hea`/`.dat` records.

---

## 4. Data Access, Symlink Wiring & Cohort Construction

### 4.1 Complete Source Matrix for Git-Ignored Directories (`data/` and `checkpoints/`)

Every git-ignored path in `data/` and `checkpoints/` is either **directly downloadable from a public repository** (PhysioNet, Hugging Face, or GitHub) or **reproducible from scratch using scripts in this repository**:

| Git-Ignored Path | How to Obtain | Exact Public Source or From-Scratch Command |
| :--- | :--- | :--- |
| `data/raw/mimic_iv_echo` | Online download (PhysioNet, credentialed) | [MIMIC-IV-ECHO (version 1.0)](https://physionet.org/content/mimic-iv-echo/1.0/) |
| `data/raw/mimic_iv_ecg` | Online download (PhysioNet, open) | [MIMIC-IV-ECG (version 1.0)](https://physionet.org/content/mimic-iv-ecg/1.0/) |
| `data/raw/mimic_iv_hosp` | Online download (PhysioNet, credentialed) | [MIMIC-IV (version 2.2)](https://physionet.org/content/mimiciv/2.2/) (`hosp/patients.csv.gz`) |
| `data/raw/echonext_mini` | Online download (PhysioNet, registered) | [EchoNext (version 1.1.1)](https://physionet.org/content/echonext/1.1.1/) |
| `data/processed/echonext_mini` | Online download (same PhysioNet release) | Same [EchoNext (version 1.1.1)](https://physionet.org/content/echonext/1.1.1/) directory (ships `EchoNext_{train,val,test}_*.npy` and `echonext_metadata_100k.csv` directly) |
| `checkpoints/ecgfounder_pretrained` | Online download (Hugging Face) | [PKUDigitalHealth/ECGFounder](https://huggingface.co/PKUDigitalHealth/ECGFounder) (`12_lead_ECGFounder.pth`, SHA256 `ee199f3781f4ae1f732973267f003da0a759ea12bddb0dd28a77faa60aca7997`; also auto-downloaded via `ECGFounder/finetune_model.py`) |
| `data/processed/mimic_iv_ext_shd/tables` | Generated locally by repo code | `python data_processing/build_mimic_iv_ext_shd_tables.py` |
| `data/processed/mimic_iv_ext_shd/{splits,manifests}` | Generated locally by repo code | `python data_processing/build_mimic_iv_ext_shd_splits.py` |
| `checkpoints/mimic_iv_ext_shd` | Generated locally by repo code | `python scripts/prepare_expert_fusion_manifests.py`, `python scripts/run_training_scheduler.py`, `python scripts/fit_probability_calibration_and_fusion.py` |
| `checkpoints/echonext_mini` | Generated locally by repo code | `python scripts/train_echonext_mini_full_scale.py` (core models & fusion) and `python echonext_mini_baselines/train.py` (single-modality baselines) |
| `checkpoints/echonext_mini_released` | Online model weights + local inference | Clone [PierreElias/IntroECG (`7-EchoNext Minimodel`)](https://github.com/PierreElias/IntroECG/tree/master/7-EchoNext%20Minimodel) and run `python scripts/reproduce_echonext_mini_released_model.py --released-model-dir <path>` |
| `checkpoints/governance_locks` | Generated locally by repo code | `python scripts/lock_thresholds_and_models.py` (bootstraps `ANALYSIS_PLAN_LOCK.json` from `manifests/analysis_plan_lock.json` and writes `MODEL_LOCK.json`) |

### 4.2 Initializing `data/` and `checkpoints/` (`scripts/setup_symlinks.sh`)
For a **public from-scratch reproduction** starting only from the online PhysioNet and Hugging Face downloads, pass `--from-scratch` to link raw inputs and initialize empty local output directories:

```bash
export MIMIC_IV_ECHO_RAW=/path/to/physionet/mimic-iv-echo
export MIMIC_IV_ECG_RAW=/path/to/physionet/mimic-iv-ecg
export MIMIC_IV_HOSP_RAW=/path/to/physionet/mimic-iv-2.2/hosp
export ECHONEXT_MINI_RAW=/path/to/physionet/echonext/1.1.1
export ECGFOUNDER_PRETRAINED_DIR=/path/to/ecgfounder_weights

bash scripts/setup_symlinks.sh --from-scratch
```

When mounting an existing precomputed workspace (read-only symlinks for both raw inputs and precomputed splits/checkpoints), omit `--from-scratch`:

```bash
bash scripts/setup_symlinks.sh
```

All scripts resolve inputs relative to the repository root through `configs/paths.yaml`.

### 4.3 Building MIMIC-IV-Ext-SHD & Training From Scratch
To construct `MIMIC-IV-Ext-SHD` and train all models across both cohorts from scratch:

```bash
# 1. Construct MIMIC-IV-Ext-SHD linkage tables and 70/15/15 patient-disjoint splits
python data_processing/build_mimic_iv_ext_shd_tables.py \
  --echo-dir data/raw/mimic_iv_echo \
  --ecg-dir data/raw/mimic_iv_ecg \
  --hosp-dir data/raw/mimic_iv_hosp \
  --out-dir data/processed/mimic_iv_ext_shd/tables

python data_processing/build_mimic_iv_ext_shd_splits.py \
  --tables-dir data/processed/mimic_iv_ext_shd/tables \
  --ecg-dir data/raw/mimic_iv_ecg \
  --out-dir data/processed/mimic_iv_ext_shd/splits \
  --manifests-dir data/processed/mimic_iv_ext_shd/manifests

python data_processing/verify_mimic_iv_ext_shd_build.py

# 2. Prepare D_expert / D_fusion manifests and train all MIMIC-IV-Ext-SHD models, ablations & fusions
python scripts/prepare_expert_fusion_manifests.py
python scripts/run_training_scheduler.py
python scripts/fit_probability_calibration_and_fusion.py
python scripts/verify_training_reproduction.py
python scripts/lock_thresholds_and_models.py

# 3. Train EchoNext-Mini full-scale models, fusions, random-init control & single-modality baselines
python scripts/train_echonext_mini_full_scale.py
python scripts/run_echonext_mini_random_init.py
python echonext_mini_baselines/train.py --model cnn1d --seed 2026
```

---

## 5. Reproducing Manuscript Figures & Tables

All aggregate CSV/JSON tables, fitted Platt calibration & fusion JSON models (`results/full_scale_benchmark/fitted_fusion_models/`), and per-seed validation/test evaluation summaries & training histories (`results/full_scale_benchmark/per_seed_runs/`) are included directly in this repository so every figure and table can be inspected or re-plotted immediately without external run artifacts.

### 5.1 Main Figures (1–8) & Main Tables (1–4)

| Manuscript Item | Analysis / Training Script(s) | Plotting Script | Direct Result File(s) in `results/` & `manifests/` |
| :--- | :--- | :--- | :--- |
| **Figure 1** (`figures/gs_ecg_overview.png`: study overview) | `scripts/audit_cohort_flow_counts.py` | `plotting/plot_fig1_overview.py`, `plotting/plot_cohort_and_architecture_figures.py` | `manifests/mimic_iv_ext_shd_splits_manifest.json`, `results/full_scale_benchmark/inference_compute_cost_table.csv` |
| **Table 1** (Cohort characteristics & reference completeness) | `scripts/audit_mimic_iv_ext_shd_completeness.py`, `scripts/audit_echonext_mini_completeness.py` | — | `results/cohort_construction/mimic_iv_ext_shd_linkage_summary.csv`, `results/cohort_construction/mimic_iv_ext_shd_tte_label_states.csv`, `results/which_deployment_and_transfer/reference_completeness_3state_test.csv` |
| **Figure 2** (`figures/gs_ecg_headline.png`: full-scale locked-test benchmark, compute & paired contrasts) | `scripts/run_training_scheduler.py`, `scripts/fit_probability_calibration_and_fusion.py`, `scripts/analyze_mimic_iv_ext_shd_benchmark.py`, `scripts/analyze_echonext_mini_benchmark.py`, `scripts/profile_inference_compute.py` | `plotting/patch_manuscript_figures.py`, `plotting/plot_full_scale_and_transfer_figures.py` | `results/full_scale_benchmark/mimic_iv_ext_shd_overall_performance.csv`, `results/full_scale_benchmark/mimic_iv_ext_shd_paired_contrasts_and_hypotheses.csv`, `results/full_scale_benchmark/echonext_mini_overall_performance.csv`, `results/full_scale_benchmark/echonext_mini_paired_contrasts_and_hypotheses.csv`, `results/full_scale_benchmark/inference_compute_cost_table.csv` |
| **Figure 3 & Table 2** (`figures/gs_ecg_when_scaling.png`; `When`: 6-budget scaling curves, same-family contrasts & crossover $n^*$) | `scripts/when_label_budget_scaling/run_internal_earlystop_scaling.py`, `scripts/what_mechanisms/run_large_budget_controls.py`, `scripts/which_deployment_and_transfer/run_echonext_mini_scaling_and_lookup.py`, `scripts/what_mechanisms/analyze_excess_deviance_and_holm.py`, `scripts/evaluate_locked_test_when_what_which.py` | `plotting/plot_fig3_when_scaling.py`, `plotting/plot_when_scaling_and_what_mechanisms.py` | Locked test (`v1-frozen`): `results/locked_test_when_what_which/{mimic_iv_ext_shd,echonext_mini}_test_*.csv`; Validation: `results/when_label_budget_scaling/{mimic_iv_ext_shd,echonext_mini}_*.csv` |
| **Figure 4 & Table 3** (`figures/gs_ecg_what_mechanisms.png`; `What`: voltage restoration, Spearman overlap, conditional log-OR, excess deviance $\Delta 2\Delta\mathrm{LL}$ & Holm grades) | `scripts/what_mechanisms/run_voltage_layernorm_head.py`, `scripts/what_mechanisms/run_voltage_linear_bypass_head.py`, `scripts/what_mechanisms/analyze_voltage_and_overlap.py`, `scripts/what_mechanisms/analyze_excess_deviance_and_holm.py`, `scripts/what_waveform_only_control/analyze_matched_waveform_only_validation.py`, `scripts/evaluate_locked_test_when_what_which.py` | `plotting/plot_fig4_what_mechanisms.py`, `plotting/plot_when_scaling_and_what_mechanisms.py` | Locked test (`v1-frozen`): `results/locked_test_when_what_which/{voltage_restoration_test_*,rank_overlap_test_*,conditional_log_or_and_excess_deviance_test,per_finding_holm_contrasts_and_evidence_grades_test,mimic_iv_ext_shd_test_waveform_only_contrasts}.csv`; Validation: `results/what_mechanisms/*.csv` |
| **Figure 5 & Table 4** (`figures/gs_ecg_which_decision.png`; `Which`: deployment lookup, bidirectional cross-system transfer, low-shot recalibration & sensitivity checks) | `scripts/analyze_cross_system_transfer.py`, `scripts/which_deployment_and_transfer/run_target_site_recalibration.py`, `scripts/analyze_mimic_iv_ext_shd_benchmark.py`, `scripts/evaluate_locked_test_when_what_which.py` | `plotting/plot_fig5_which_decision.py`, `plotting/plot_full_scale_and_transfer_figures.py` | `results/which_deployment_and_transfer/{cross_system_transfer_*,sensitivity_*,deployment_lookup_rules.json}`; Locked test (`v1-frozen`): `results/locked_test_when_what_which/{between_system_heterogeneity_test,deployment_regret_shared11_test,target_site_low_shot_recalibration_test,target_site_zeroshot_contrasts_test}.csv` |
| **Figure 6** (`figures/gs_ecg_referral_triage.png`: fixed-capacity referral triage, score tiers, Low-tier missed-pathology audit & calibration) | `scripts/lock_thresholds_and_models.py`, `scripts/analyze_mimic_iv_ext_shd_benchmark.py`, `scripts/analyze_echonext_mini_benchmark.py`, `scripts/evaluate_echonext_mini_fixed_capacity.py` | `plotting/patch_manuscript_figures.py`, `plotting/plot_full_scale_and_transfer_figures.py`, `plotting/plot_echonext_mini_fixed_capacity.py` | `results/referral_triage_and_calibration/mimic_iv_ext_shd_fixed_capacity_referral.csv`, `results/referral_triage_and_calibration/mimic_iv_ext_shd_30pct_multi_condition_coverage.csv`, `results/referral_triage_and_calibration/mimic_iv_ext_shd_three_risk_tiers.csv`, `results/referral_triage_and_calibration/mimic_iv_ext_shd_low_tier_missed_pathology_summary.csv`, `results/referral_triage_and_calibration/mimic_iv_ext_shd_calibration_reliability_bins.csv`, `results/referral_triage_and_calibration/echonext_mini_fixed_capacity_referral.csv`, `results/referral_triage_and_calibration/echonext_mini_calibration_reliability_bins.csv` |
| **Figure 7** (`figures/mimic_shd_data_processing_workflow.png`: MIMIC-IV-Ext-SHD cohort flow) | `data_processing/build_mimic_iv_ext_shd_tables.py`, `scripts/audit_cohort_flow_counts.py` | `plotting/patch_manuscript_figures.py`, `plotting/plot_cohort_and_architecture_figures.py` | `manifests/mimic_iv_ext_shd_tables_manifest.json`, `manifests/mimic_iv_ext_shd_splits_manifest.json` |
| **Figure 8** (`figures/GS_ECG_architecture.png`: GS-ECG decoupled architecture & DGRNet backbone) | `shd/models/specialist_next.py`, `shd/models/n16_configurable.py` | `plotting/plot_cohort_and_architecture_figures.py` | `configs/models/dgrnet.yaml`, `configs/models/ecgfounder_frozen.yaml`, `configs/models/g_plus_s_fusion.yaml` |

### 5.2 Supplementary Figures (S1–S2) & Supplementary Tables (S1–S17)

| Supplementary Item | Direct Result File(s) / Script(s) |
| :--- | :--- |
| **Supp. Table S1** (MIMIC-IV-Ext-SHD overall locked test) | `results/full_scale_benchmark/mimic_iv_ext_shd_overall_performance.csv` |
| **Supp. Table S2** (EchoNext-Mini overall locked test) | `results/full_scale_benchmark/echonext_mini_overall_performance.csv`, `results/full_scale_benchmark/echonext_mini_baselines_summary.csv` |
| **Supp. Table S3** (MIMIC-IV-Ext-SHD per-output locked test) | `results/full_scale_benchmark/mimic_iv_ext_shd_per_finding_performance.csv` |
| **Supp. Table S4** (EchoNext-Mini 11 harmonized outputs) | `results/which_deployment_and_transfer/cross_system_transfer_per_finding.csv`, `results/which_deployment_and_transfer/cross_system_transfer_overall.csv` |
| **Supp. Table S5** (Training conditions of all evaluated models) | `results/full_scale_benchmark/training_conditions_summary.csv`, `configs/models/*.yaml` |
| **Supp. Table S6** (Architectural, single-factor & random-init controls) | `results/full_scale_benchmark/mimic_iv_ext_shd_overall_performance.csv`, `results/full_scale_benchmark/mimic_iv_ext_shd_paired_contrasts_and_hypotheses.csv`, `results/full_scale_benchmark/echonext_mini_random_init_overall_performance.csv`, `results/full_scale_benchmark/echonext_mini_random_init_paired_contrasts.csv` |
| **Supp. Table S7 & Supp. Figure S1** (`figures/supp_concept_matrix_11x7.png`; $11 \times 7$ ECG-concept matrix & `S'` null) | `plotting/plot_supp_concept_matrix_11x7.py`; Locked test (`v1-frozen`): `results/locked_test_when_what_which/concept_matrix_11x7_test_{all_budgets_cells,block_contrast_summary,positive_counts}.csv`; Validation: `results/what_mechanisms/concept_matrix_11x7_{all_budgets_cells,block_contrast_summary,positive_counts}.csv` |
| **Supp. Table S8** (Locked-test sensitivity analyses & 3-state completeness) | `results/which_deployment_and_transfer/sensitivity_linkage_window_30d_90d.csv`, `results/which_deployment_and_transfer/sensitivity_linkage_window_4bins.csv`, `results/which_deployment_and_transfer/reference_completeness_3state_test.csv`, `results/which_deployment_and_transfer/sensitivity_confirmed_reference_subsets.csv`, `results/which_deployment_and_transfer/sensitivity_relaxed_lvwt_eligibility.csv` |
| **Supp. Table S9 & Supp. Figure S2** (`figures/supp_calibration_curves.png`; probability calibration & reliability curves) | `plotting/plot_supp_calibration_curves.py`, `results/referral_triage_and_calibration/mimic_iv_ext_shd_calibration_brier_summary.csv`, `results/referral_triage_and_calibration/mimic_iv_ext_shd_calibration_reliability_bins.csv`, `results/referral_triage_and_calibration/echonext_mini_calibration_brier_summary.csv`, `results/referral_triage_and_calibration/echonext_mini_calibration_reliability_bins.csv`, `results/which_deployment_and_transfer/cross_system_transfer_calibration.csv` |
| **Supp. Table S10** (Fixed-capacity referral yield & 30% multi-condition coverage) | `results/referral_triage_and_calibration/mimic_iv_ext_shd_fixed_capacity_referral.csv`, `results/referral_triage_and_calibration/mimic_iv_ext_shd_30pct_multi_condition_coverage.csv`, `results/referral_triage_and_calibration/echonext_mini_fixed_capacity_referral.csv` |
| **Supp. Table S11** (Patient-level $2 \times 2$ referral concordance & reclassification) | `results/referral_triage_and_calibration/mimic_iv_ext_shd_referral_concordance_2x2.csv`, `results/referral_triage_and_calibration/echonext_mini_referral_concordance_2x2.csv` |
| **Supp. Table S12** (Operating points, 3 risk tiers & Low-tier missed pathology) | `results/referral_triage_and_calibration/mimic_iv_ext_shd_operating_points_and_bayes_projection.csv`, `results/referral_triage_and_calibration/mimic_iv_ext_shd_three_risk_tiers.csv`, `results/referral_triage_and_calibration/mimic_iv_ext_shd_low_tier_missed_pathology_summary.csv`, `results/referral_triage_and_calibration/mimic_iv_ext_shd_locked_thresholds_summary.csv` |
| **Supp. Table S13** (MIMIC-IV-Ext-SHD ECG eligibility & QC criteria) | `manifests/mimic_iv_ext_shd_tables_manifest.json`, `results/cohort_construction/mimic_iv_ext_shd_linkage_summary.csv` |
| **Supp. Table S14** (MIMIC-IV-Ext-SHD echocardiographic outcome definitions) | `data_processing/build_mimic_iv_ext_shd_tables.py`, `results/cohort_construction/mimic_iv_ext_shd_tte_categorical_value_map.csv`, `results/cohort_construction/mimic_iv_ext_shd_prosthetic_valve_exclusions_pass1.csv`, `results/cohort_construction/mimic_iv_ext_shd_prosthetic_valve_exclusions_pass2.csv` |
| **Supp. Table S15** (Three-seed per-seed validation performance) | `scripts/extract_validation_per_seed_tables.py`, `results/full_scale_benchmark/mimic_iv_ext_shd_validation_per_seed.csv`, `results/full_scale_benchmark/per_seed_runs/` |
| **Supp. Table S16** (Validation comparison of randomly initialized ECGFounder vs ECGFounder-FT & grid search) | `results/full_scale_benchmark/mimic_iv_ext_shd_validation_random_init_contrasts.csv`, `results/full_scale_benchmark/mimic_iv_ext_shd_ecgfounder_ft_grid_search.csv`, `results/full_scale_benchmark/mimic_iv_ext_shd_ecgfounder_random_init_grid_search.csv`, `results/full_scale_benchmark/echonext_mini_ecgfounder_ft_grid_search.csv`, `results/full_scale_benchmark/echonext_mini_ecgfounder_random_init_grid_search.csv` |
| **Supp. Table S17** (Comparison of Welch–Satterthwaite $t$-CI, pure draw $t$-CI & joint bootstrap CI) | Validation: `results/when_label_budget_scaling/{mimic_iv_ext_shd,echonext_mini}_same_family_contrasts.csv`, `results/when_label_budget_scaling/dual_system_scaling_summary.json`; Locked test (`v1-frozen`): `results/locked_test_when_what_which/{mimic_iv_ext_shd,echonext_mini}_test_same_family_contrasts.csv`, `results/locked_test_when_what_which/dual_system_test_scaling_summary.json` |
| **Pre-test vs. Locked-test Audit** (130-row side-by-side claim comparison) | `scripts/compare_validation_vs_locked_test.py`, `results/locked_test_when_what_which/validation_vs_locked_test_claim_comparison.csv` |

---

## 6. Split Governance & Locked-Test Evaluation Protocol

To prevent data leakage across model training, probability calibration, hyperparameter tuning, and clinical threshold locking, each cohort is strictly partitioned by patient identifier:

1. **Predictor training ($\mathcal{D}_{\mathrm{expert}}$)**: 85% of training patients (`30,161` in `MIMIC-IV-Ext-SHD`; `22,285` in `EchoNext-Mini`) train base predictors (`G`, `S`, `ECGFounder-FT`, ablations, and baselines).
2. **Calibration and fusion ($\mathcal{D}_{\mathrm{fusion}}$)**: Held-out 15% of training patients (`5,322` in `MIMIC-IV-Ext-SHD`; `3,933` in `EchoNext-Mini`) fit label-wise Platt slopes/intercepts ($\gamma_{b,j}, \beta_{b,j}$) and fusion weights ($\alpha_j$) with all neural checkpoints frozen. The fitted JSON parameters are stored in `results/full_scale_benchmark/fitted_fusion_models/`.
3. **Validation split**: `7,603` patients in `MIMIC-IV-Ext-SHD` and `4,626` patients in `EchoNext-Mini` (latest eligible ECG per patient) govern early stopping, hyperparameter selection, clinical probability cutoffs, pre-freeze exploratory development and lookup rules (`results/when_label_budget_scaling/`, `results/what_mechanisms/`), and post-freeze seed, hyperparameter, and interval audits (Supplementary Tables S15–S17), whereas the frozen **When / What / Which** evaluation suite ran once on the locked test splits after `v1-frozen` (`results/locked_test_when_what_which/`), and low-shot target-site recalibration subsets ($n = 100$ and $n = 300$) were sampled from the disjoint `EchoNext-Mini` training split.
4. **Locked test split & audit guard**: `7,604` patients in `MIMIC-IV-Ext-SHD` and `5,442` patients in `EchoNext-Mini` are protected at the data layer by `shd/data/test_guard.py`. Any read of locked test inputs or labels requires SHA256 verification of both `checkpoints/governance_locks/ANALYSIS_PLAN_LOCK.json` and `checkpoints/governance_locks/MODEL_LOCK.json` and appends an immutable audit record to `checkpoints/governance_locks/TEST_ACCESS_LOG.jsonl`.

To inspect readiness without touching locked test splits:

```bash
python scripts/run_locked_test_evaluation_once.py --dry-run
```

For the single authorized locked-test evaluation session after creating the frozen Git tag (`v1-frozen`, permanently anchored at the pre-test commit):

```bash
python scripts/run_locked_test_evaluation_once.py --split test --confirm-frozen-tag v1-frozen
python scripts/compare_validation_vs_locked_test.py
```

The resulting locked-test aggregate tables across both `MIMIC-IV-Ext-SHD` ($n = 7{,}604$) and `EchoNext-Mini` ($n = 5{,}442$) are archived in `results/locked_test_when_what_which/`, together with the side-by-side pre-test validation versus locked-test audit in `results/locked_test_when_what_which/validation_vs_locked_test_claim_comparison.csv`.

---

## 7. Data & Code Availability

- **Data availability**: MIMIC-IV (version 2.2) and MIMIC-IV-ECHO (version 1.0) are available on PhysioNet to credentialed users who complete the required training and sign the data use agreement. MIMIC-IV-ECG (version 1.0) is openly available on PhysioNet. The EchoNext-Mini Dataset (EchoNext version 1.1.1) is available on PhysioNet to registered users who sign its data use agreement. Derived patient-level labels and split maps are excluded from this repository in compliance with PhysioNet data use agreements.
- **Third-party code & licence**: The `ECGFounder/` directory retains its upstream licence in `ECGFounder/LICENSE`.
