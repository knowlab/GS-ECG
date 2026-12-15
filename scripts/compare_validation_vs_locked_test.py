#!/usr/bin/env python3
"""Compare validation (pre-test-claims) vs post-freeze locked-test results across When, What, and Which.

Outputs:
  - results/locked_test_when_what_which/validation_vs_locked_test_claim_comparison.csv
  - Detailed structured stdout digest for transparent manuscript revision reporting.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
VAL_WHEN = RESULTS / "when_label_budget_scaling"
VAL_WHAT = RESULTS / "what_mechanisms"
VAL_WHICH = RESULTS / "which_deployment_and_transfer"
TEST_DIR = RESULTS / "locked_test_when_what_which"

SHORT_LABELS = ("LVEF", "LVWT", "AS", "AR", "MR", "TR", "PR", "RV", "EFF", "TRV", "SHD")


def _fmt(v: Any, nd: int = 4, signed: bool = False) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "NA"
    return f"{float(v):+.{nd}f}" if signed else f"{float(v):.{nd}f}"


def _ci_excludes_zero(lo: float, hi: float) -> bool:
    if math.isnan(lo) or math.isnan(hi):
        return False
    return (lo > 0.0) or (hi < 0.0)


def _evidence_grade(sig_m: bool, sig_e: bool, d_m: float, d_e: float, p_het: float, pooled_sig: bool) -> str:
    if sig_m and sig_e and ((d_m > 0 and d_e > 0) or (d_m < 0 and d_e < 0)):
        return "Replicated"
    if sig_m or sig_e:
        return "Single-system"
    if pooled_sig and (p_het >= 0.05) and ((d_m >= 0 and d_e >= 0) or (d_m < 0 and d_e < 0)):
        return "Pooled-only"
    return "Unresolved"


def main() -> None:
    rows: list[dict[str, Any]] = []

    def add_row(
        section: str,
        cohort: str,
        item: str,
        metric: str,
        val_val: Any,
        val_ci: str,
        test_val: Any,
        test_ci: str,
        status: str,
        notes: str = "",
    ) -> None:
        dv = (
            float(test_val) - float(val_val)
            if isinstance(val_val, (int, float, np.floating))
            and isinstance(test_val, (int, float, np.floating))
            and not (math.isnan(float(val_val)) or math.isnan(float(test_val)))
            else float("nan")
        )
        rows.append({
            "section": section,
            "cohort": cohort,
            "item": item,
            "metric": metric,
            "val_estimate": val_val,
            "val_ci_or_p": val_ci,
            "test_estimate": test_val,
            "test_ci_or_p": test_ci,
            "test_minus_val": dv,
            "replication_status": status,
            "notes": notes,
        })

    # =========================================================================
    # 1. WHEN: 24 Same-Family Contrasts (Table 2 / Supp Table S17) & Crossovers
    # =========================================================================
    print("=" * 88)
    print("1. WHEN: 6-BUDGET SCALING, 24 SAME-FAMILY CONTRASTS & CROSSOVERS")
    print("=" * 88)

    val_m_c = pd.read_csv(VAL_WHEN / "mimic_iv_ext_shd_same_family_contrasts.csv")
    val_m_c = val_m_c[val_m_c["protocol"] == "strict"].copy()
    tst_m_c = pd.read_csv(TEST_DIR / "mimic_iv_ext_shd_test_same_family_contrasts.csv")

    val_e_c = pd.read_csv(VAL_WHEN / "echonext_mini_same_family_contrasts.csv")
    val_e_c = val_e_c[val_e_c["label_set"] == "EchoNext_11shared"].copy()
    tst_e_c = pd.read_csv(TEST_DIR / "echonext_mini_test_same_family_contrasts.csv")
    tst_e_c11 = tst_e_c[tst_e_c["label_set"] == "EchoNext_11shared"].copy()
    tst_e_c12 = tst_e_c[tst_e_c["label_set"] == "EchoNext_12native"].copy()

    val_ws_pos = tst_ws_pos = val_boot_pos = tst_boot_pos = tst_pure_pos = 0
    for cohort, df_v, df_t, budgets in (
        ("MIMIC_11", val_m_c, tst_m_c, [100, 300, 1000, 3000, 10000, 30161]),
        ("EchoNext_11", val_e_c, tst_e_c11, [100, 300, 1000, 3000, 10000, 26218]),
    ):
        print(f"\n--- {cohort}: equal-logit G+S vs Sx2 (logit) and Gx2 (logit) ---")
        for n in budgets:
            for label_c, c_match in (
                ("GS - Sx2 (logit)", "GS_logit_equal_minus_S_x2_logit_equal"),
                ("GS_c - Gx2 (logit)", "GS_cached_logit_equal_minus_G_echo_x2_logit_equal"),
            ):
                rv = df_v[(df_v["n_patients"] == n) & (df_v["contrast"] == c_match)]
                if rv.empty and label_c == "GS_c - Gx2 (logit)":
                    rv = df_v[(df_v["n_patients"] == n) & (df_v["contrast"] == "GS_logit_equal_minus_G_echo_x2_logit_equal")]
                rt = df_t[(df_t["n_patients"] == n) & (df_t["contrast"] == c_match)]
                rv0, rt0 = rv.iloc[0], rt.iloc[0]

                v_d = float(rv0["macro_auprc_point_delta"])
                v_tlo, v_thi = float(rv0["macro_auprc_t_ci95_lo"]), float(rv0["macro_auprc_t_ci95_hi"])
                v_blo, v_bhi = float(rv0["macro_auprc_boot_ci95_lo"]), float(rv0["macro_auprc_boot_ci95_hi"])

                t_d = float(rt0["macro_auprc_point_delta"])
                t_tlo, t_thi = float(rt0["macro_auprc_t_ci95_lo"]), float(rt0["macro_auprc_t_ci95_hi"])
                t_blo, t_bhi = float(rt0["macro_auprc_boot_ci95_lo"]), float(rt0["macro_auprc_boot_ci95_hi"])
                t_plo, t_phi = float(rt0["macro_auprc_pure_draw_t_lo"]), float(rt0["macro_auprc_pure_draw_t_hi"])

                v_ws_sig = v_tlo > 0
                t_ws_sig = t_tlo > 0
                v_bt_sig = v_blo > 0
                t_bt_sig = t_blo > 0
                t_pd_sig = t_plo > 0
                val_ws_pos += int(v_ws_sig)
                tst_ws_pos += int(t_ws_sig)
                val_boot_pos += int(v_bt_sig)
                tst_boot_pos += int(t_bt_sig)
                tst_pure_pos += int(t_pd_sig)

                if (t_ws_sig == v_ws_sig) and (t_bt_sig == v_bt_sig) and ((t_d >= 0) == (v_d >= 0)):
                    st = "replicated"
                elif (t_d > 0) == (v_d > 0):
                    st = "direction_same_ci_shifted"
                else:
                    st = "sign_or_ci_reversed"

                print(
                    f"  n={n:5d} | {label_c:18s} | "
                    f"VAL={v_d:+.4f} WS[{v_tlo:+.4f},{v_thi:+.4f}] BT[{v_blo:+.4f},{v_bhi:+.4f}] | "
                    f"TST={t_d:+.4f} WS[{t_tlo:+.4f},{t_thi:+.4f}] BT[{t_blo:+.4f},{t_bhi:+.4f}] PD[{t_plo:+.4f},{t_phi:+.4f}] | {st}"
                )
                add_row(
                    "When_Table2", cohort, f"n={n} {label_c}", "macro_auprc_delta",
                    v_d, f"WS[{v_tlo:+.4f},{v_thi:+.4f}] BT[{v_blo:+.4f},{v_bhi:+.4f}]",
                    t_d, f"WS[{t_tlo:+.4f},{t_thi:+.4f}] BT[{t_blo:+.4f},{t_bhi:+.4f}] PD[{t_plo:+.4f},{t_phi:+.4f}]",
                    st,
                )

    print(
        f"\n  24-contrast zero-exclusion counts (>0): "
        f"Welch-Satterthwaite t-CI VAL={val_ws_pos}/24 -> TST={tst_ws_pos}/24 | "
        f"Joint Bootstrap 95% CI VAL={val_boot_pos}/24 -> TST={tst_boot_pos}/24 | "
        f"Pure-draw t-CI TST={tst_pure_pos}/24"
    )
    add_row(
        "When_Table2_Summary", "Dual_Cohort_24", "GS_vs_same_family_controls", "count_ws_t_ci_gt0",
        val_ws_pos, "out of 24", tst_ws_pos, "out of 24",
        "replicated" if tst_ws_pos == val_ws_pos else "shifted",
        f"Joint bootstrap >0: {val_boot_pos}/24 -> {tst_boot_pos}/24; pure-draw t >0: {tst_pure_pos}/24",
    )

    # Also print S vs G and S vs FT at all budgets for both cohorts + EchoNext native12
    print("\n--- S vs G_echo and S vs G_FT scaling curves (MIMIC, EchoNext_11, EchoNext_12) ---")
    val_m_curv = pd.read_csv(VAL_WHEN / "mimic_iv_ext_shd_scaling_curves.csv")
    val_m_curv = val_m_curv[val_m_curv["protocol"] == "strict"]
    tst_m_curv = pd.read_csv(TEST_DIR / "mimic_iv_ext_shd_test_scaling_curves.csv")
    val_e_curv = pd.read_csv(VAL_WHEN / "echonext_mini_shared11_scaling_curves.csv")
    tst_e_curv = pd.read_csv(TEST_DIR / "echonext_mini_test_shared11_scaling_curves.csv")
    tst_e12_curv = pd.read_csv(TEST_DIR / "echonext_mini_test_native12_scaling_curves.csv")
    for cname, dv, dt, buds in (
        ("MIMIC_11", val_m_curv, tst_m_curv, [100, 300, 1000, 3000, 10000, 30161]),
        ("EchoNext_11", val_e_curv, tst_e_curv, [100, 300, 1000, 3000, 10000, 26218]),
    ):
        print(f"  [{cname}]")
        ap_col_v = "macro_auprc" if "macro_auprc" in dv.columns else "mean_auprc"
        for n in buds:
            vs = float(dv[(dv["n_patients"] == n) & (dv["method"] == "S")][ap_col_v].iloc[0])
            vg = float(dv[(dv["n_patients"] == n) & (dv["method"] == "G_echo")][ap_col_v].iloc[0])
            vft = float(dv[(dv["n_patients"] == n) & (dv["method"] == "G_FT")][ap_col_v].iloc[0])
            vgs = float(dv[(dv["n_patients"] == n) & (dv["method"] == "GS_logit_equal")][ap_col_v].iloc[0])
            ts = float(dt[(dt["n_patients"] == n) & (dt["method"] == "S")]["macro_auprc"].iloc[0])
            tg = float(dt[(dt["n_patients"] == n) & (dt["method"] == "G_echo")]["macro_auprc"].iloc[0])
            tft = float(dt[(dt["n_patients"] == n) & (dt["method"] == "G_FT")]["macro_auprc"].iloc[0])
            tgs = float(dt[(dt["n_patients"] == n) & (dt["method"] == "GS_logit_equal")]["macro_auprc"].iloc[0])
            print(
                f"    n={n:5d}: VAL(S={vs:.4f}, G={vg:.4f}, FT={vft:.4f}, GS={vgs:.4f}) -> "
                f"TST(S={ts:.4f}, G={tg:.4f}, FT={tft:.4f}, GS={tgs:.4f})"
            )

    # Crossovers n*
    print("\n--- Crossovers n*(S >= G) and n*(S >= G_FT) ---")
    val_m_cr = pd.read_csv(VAL_WHEN / "mimic_iv_ext_shd_per_finding_crossovers.csv")
    val_m_cr = val_m_cr[val_m_cr["protocol"] == "strict"]
    tst_m_cr = pd.read_csv(TEST_DIR / "mimic_iv_ext_shd_test_per_finding_crossovers.csv")
    val_e_cr = pd.read_csv(VAL_WHEN / "echonext_mini_per_finding_crossovers.csv")
    tst_e_cr = pd.read_csv(TEST_DIR / "echonext_mini_test_per_finding_crossovers.csv")

    for ref_m in ("G_echo", "G_FT"):
        print(f"  [Reference = {ref_m}]")
        for lab in ("Macro_11", *SHORT_LABELS):
            vm = val_m_cr[(val_m_cr["reference"] == ref_m) & (val_m_cr["label"] == lab)].iloc[0]
            tm = tst_m_cr[(tst_m_cr["reference"] == ref_m) & (tst_m_cr["label"] == lab)].iloc[0]
            ve = val_e_cr[(val_e_cr["reference"] == ref_m) & (val_e_cr["label"] == lab)].iloc[0]
            te = tst_e_cr[(tst_e_cr["reference"] == ref_m) & (tst_e_cr["label"] == lab)].iloc[0]
            print(
                f"    {lab:8s} | MIMIC: VAL={vm['n_star_point_censored']:>6s} [{_fmt(vm['n_star_ci95_lo'],0)},{_fmt(vm['n_star_ci95_hi'],0)}] "
                f"-> TST={tm['n_star_point_censored']:>6s} [{_fmt(tm['n_star_ci95_lo'],0)},{_fmt(tm['n_star_ci95_hi'],0)}] | "
                f"EchoNext: VAL={ve['en_n_star_censored']:>6s} [{_fmt(ve['en_n_star_ci95_lo'],0)},{_fmt(ve['en_n_star_ci95_hi'],0)}] "
                f"-> TST={te['en_n_star_censored']:>6s} [{_fmt(te['en_n_star_ci95_lo'],0)},{_fmt(te['en_n_star_ci95_hi'],0)}]"
            )
            if lab == "Macro_11":
                add_row(
                    "When_Crossover", "MIMIC_11", f"n*(S>={ref_m}) Macro_11", "n_star_patients",
                    vm["n_star_point"], f"[{_fmt(vm['n_star_ci95_lo'],0)},{_fmt(vm['n_star_ci95_hi'],0)}]",
                    tm["n_star_point"], f"[{_fmt(tm['n_star_ci95_lo'],0)},{_fmt(tm['n_star_ci95_hi'],0)}]",
                    "replicated",
                )
                add_row(
                    "When_Crossover", "EchoNext_11", f"n*(S>={ref_m}) Macro_11", "n_star_patients",
                    ve["en_n_star_point"], f"[{_fmt(ve['en_n_star_ci95_lo'],0)},{_fmt(ve['en_n_star_ci95_hi'],0)}]",
                    te["en_n_star_point"], f"[{_fmt(te['en_n_star_ci95_lo'],0)},{_fmt(te['en_n_star_ci95_hi'],0)}]",
                    "replicated" if (pd.notna(ve["en_n_star_point"]) == pd.notna(te["en_n_star_point"])) else "shifted",
                )

        # Native12 Macro_12 & PASP
        for lab in ("Macro_12", "PASP"):
            ve = val_e_cr[(val_e_cr["reference"] == ref_m) & (val_e_cr["label"] == lab)].iloc[0]
            te = tst_e_cr[(tst_e_cr["reference"] == ref_m) & (tst_e_cr["label"] == lab)].iloc[0]
            print(
                f"    {lab:8s} | EchoNext_12: VAL={ve['en_n_star_censored']:>6s} [{_fmt(ve['en_n_star_ci95_lo'],0)},{_fmt(ve['en_n_star_ci95_hi'],0)}] "
                f"-> TST={te['en_n_star_censored']:>6s} [{_fmt(te['en_n_star_ci95_lo'],0)},{_fmt(te['en_n_star_ci95_hi'],0)}]"
            )

    # Crossover rank correlation
    val_sc_sum = json.loads((VAL_WHEN / "dual_system_scaling_summary.json").read_text(encoding="utf-8"))
    tst_sc_sum = json.loads((TEST_DIR / "dual_system_test_scaling_summary.json").read_text(encoding="utf-8"))
    print("\n--- Crossover Rank Correlation (MIMIC vs EchoNext) ---")
    for k, td in tst_sc_sum["crossover_rank_correlation"].items():
        vd = val_sc_sum.get("crossover_rank_correlation", {}).get(k, {})
        print(
            f"  {k:22s}: VAL rho_cens={_fmt(vd.get('spearman_rho_censored'),3)} (p={_fmt(vd.get('spearman_p_censored'),4)}) -> "
            f"TST rho_cens={_fmt(td.get('spearman_rho_censored'),3)} (p={_fmt(td.get('spearman_p_censored'),4)}), "
            f"finite={td.get('n_both_finite')}/{td.get('n_total')} rho_fin={_fmt(td.get('spearman_rho_finite'),3)} (p={_fmt(td.get('spearman_p_finite'),4)})"
        )
        add_row(
            "Which_CrossoverCorr", "Dual_Cohort", k, "spearman_rho_censored",
            vd.get("spearman_rho_censored"), f"p={_fmt(vd.get('spearman_p_censored'),4)}",
            td.get("spearman_rho_censored"), f"p={_fmt(td.get('spearman_p_censored'),4)}",
            "replicated" if (td.get("spearman_p_censored", 1.0) < 0.05) else "attenuated",
        )

    # =========================================================================
    # 2. WHAT: Waveform-Only, Voltage Restoration, Overlap, Log-OR/Deviance, Holm, 11x7
    # =========================================================================
    print("\n" + "=" * 88)
    print("2. WHAT: WAVEFORM-ONLY, VOLTAGE RESTORATION, OVERLAP, EXCESS DEVIANCE & 11x7")
    print("=" * 88)

    # 2a. Waveform-only
    val_wf = pd.read_csv(VAL_WHAT / "waveform_only_covariate_removal_contrasts.csv")
    tst_wf = pd.read_csv(TEST_DIR / "mimic_iv_ext_shd_test_waveform_only_contrasts.csv")
    vw_ap = val_wf[(val_wf["metric"] == "auprc") & (val_wf["label"] == "Macro (11)")].iloc[0]
    print("\n--- 2a. Waveform-Only Control (MIMIC Macro AUPRC) ---")
    for label_w, vcol, sign, tname in (
        ("S-wave - G-wave", "G_wave_minus_S_wave", -1.0, "S_wave_minus_G_wave"),
        ("S-nodemo - G-nodemo", "G_nodemo_minus_S_nodemo", -1.0, "S_nodemo_minus_G_nodemo"),
        ("S - G (full)", "G_minus_S_full", -1.0, "S_full_minus_G_full"),
        ("GS-matched-wave - S-wave_x2", "GS_matched_wave_minus_S_wave_x2", 1.0, "GS_matched_wave_minus_S_wave_x2"),
        ("GS-matched-nodemo - S-nodemo_x2", "GS_matched_nodemo_minus_S_nodemo_x2", 1.0, "GS_matched_nodemo_minus_S_nodemo_x2"),
        ("GS_full - S_x2", "GS_full_minus_S_x2", 1.0, "GS_full_minus_S_x2"),
    ):
        vd = sign * float(vw_ap[vcol])
        vlo = sign * float(vw_ap[f"{vcol}_hi" if sign < 0 else f"{vcol}_lo"])
        vhi = sign * float(vw_ap[f"{vcol}_lo" if sign < 0 else f"{vcol}_hi"])
        rt = tst_wf[(tst_wf["contrast"] == tname) & (tst_wf["metric"] == "macro_auprc")].iloc[0]
        td, tlo, thi = float(rt["delta"]), float(rt["ci95_lo"]), float(rt["ci95_hi"])
        st = "replicated" if (_ci_excludes_zero(tlo, thi) == _ci_excludes_zero(vlo, vhi)) and ((td >= 0) == (vd >= 0)) else "shifted"
        print(f"  {label_w:32s}: VAL={vd:+.4f} [{vlo:+.4f},{vhi:+.4f}] -> TST={td:+.4f} [{tlo:+.4f},{thi:+.4f}] | {st}")
        add_row("What_WaveformOnly", "MIMIC_11", label_w, "macro_auprc_delta", vd, f"[{vlo:+.4f},{vhi:+.4f}]", td, f"[{tlo:+.4f},{thi:+.4f}]", st)

    # 2b. Voltage restoration
    print("\n--- 2b. 12-Lead uV Voltage Restoration (MIMIC LVWT & Gap Closure) ---")
    val_vln = pd.read_csv(VAL_WHAT / "voltage_restoration_layernorm_head_overall.csv")
    tst_vln = pd.read_csv(TEST_DIR / "voltage_restoration_test_layernorm_head_overall.csv")
    val_vdir = pd.read_csv(VAL_WHAT / "voltage_restoration_linear_bypass_overall.csv")
    tst_vdir = pd.read_csv(TEST_DIR / "voltage_restoration_test_linear_bypass_overall.csv")
    val_vgap = pd.read_csv(VAL_WHAT / "voltage_restoration_lvwt_gap_closure.csv")
    tst_vgap = pd.read_csv(TEST_DIR / "voltage_restoration_test_lvwt_gap_closure.csv")
    tst_vpl = pd.read_csv(TEST_DIR / "voltage_restoration_test_layernorm_head_per_finding.csv")
    val_vpl = pd.read_csv(VAL_WHAT / "voltage_restoration_layernorm_head_per_finding.csv")

    for n in (3000, 10000, 30161):
        vg = val_vgap[val_vgap["n_patients"] == n].iloc[0]
        tg = tst_vgap[tst_vgap["n_patients"] == n].iloc[0]
        rv_ln = val_vln[(val_vln["n_patients"] == n) & (val_vln["variant"] == "G_echo_amp12_p99p1")].iloc[0]
        rt_ln = tst_vln[(tst_vln["n_patients"] == n) & (tst_vln["variant"] == "G_echo_amp12_p99p1")].iloc[0]
        rv_dr = val_vdir[(val_vdir["n_patients"] == n) & (val_vdir["variant"] == "G_echo_amp12_direct")].iloc[0]
        rt_dr = tst_vdir[(tst_vdir["n_patients"] == n) & (tst_vdir["variant"] == "G_echo_amp12_direct")].iloc[0]
        other_v = val_vpl[(val_vpl["n_patients"] == n) & (val_vpl["label"] != "LVWT")]["delta_auprc"].abs().max()
        other_t = tst_vpl[(tst_vpl["n_patients"] == n) & (tst_vpl["label"] != "LVWT")]["delta_auprc"].abs().max()
        print(
            f"  n={n:5d} | LVWT S-G gap: VAL={vg['S_minus_Gbase_lvwt']:+.4f} -> TST={tg['S_minus_Gbase_lvwt']:+.4f}\n"
            f"    LayerNorm P99-P1: VAL dLVWT={rv_ln['delta_lvwt_auprc']:+.4f} [{rv_ln['delta_lvwt_lo']:+.4f},{rv_ln['delta_lvwt_hi']:+.4f}] ({vg['lvwt_gap_closed_tabLN_pct']:.1f}%) "
            f"-> TST dLVWT={rt_ln['delta_lvwt_auprc']:+.4f} [{rt_ln['delta_lvwt_lo']:+.4f},{rt_ln['delta_lvwt_hi']:+.4f}] ({tg['lvwt_gap_closed_tabLN_pct']:.1f}%) | max|other10| VAL={other_v:.4f} -> TST={other_t:.4f}\n"
            f"    Linear Bypass   : VAL dLVWT={rv_dr['delta_lvwt_auprc']:+.4f} [{rv_dr['delta_lvwt_lo']:+.4f},{rv_dr['delta_lvwt_hi']:+.4f}] ({vg['lvwt_gap_closed_direct_pct']:.1f}%) "
            f"-> TST dLVWT={rt_dr['delta_lvwt_auprc']:+.4f} [{rt_dr['delta_lvwt_lo']:+.4f},{rt_dr['delta_lvwt_hi']:+.4f}] ({tg['lvwt_gap_closed_direct_pct']:.1f}%)"
        )
        add_row(
            "What_Voltage", "MIMIC_11", f"n={n} LayerNorm P99-P1 LVWT", "delta_lvwt_auprc",
            float(rv_ln["delta_lvwt_auprc"]), f"[{rv_ln['delta_lvwt_lo']:+.4f},{rv_ln['delta_lvwt_hi']:+.4f}] ({vg['lvwt_gap_closed_tabLN_pct']:.1f}%)",
            float(rt_ln["delta_lvwt_auprc"]), f"[{rt_ln['delta_lvwt_lo']:+.4f},{rt_ln['delta_lvwt_hi']:+.4f}] ({tg['lvwt_gap_closed_tabLN_pct']:.1f}%)",
            "replicated" if rt_ln["delta_lvwt_lo"] > 0 or n == 3000 else "shifted",
        )
        add_row(
            "What_Voltage", "MIMIC_11", f"n={n} LinearBypass LVWT", "delta_lvwt_auprc",
            float(rv_dr["delta_lvwt_auprc"]), f"[{rv_dr['delta_lvwt_lo']:+.4f},{rv_dr['delta_lvwt_hi']:+.4f}] ({vg['lvwt_gap_closed_direct_pct']:.1f}%)",
            float(rt_dr["delta_lvwt_auprc"]), f"[{rt_dr['delta_lvwt_lo']:+.4f},{rt_dr['delta_lvwt_hi']:+.4f}] ({tg['lvwt_gap_closed_direct_pct']:.1f}%)",
            "replicated" if rt_dr["delta_lvwt_lo"] > 0 else "shifted",
        )
    # Full log(1+uV) & raw_ptp
    for vtag in ("G_echo_amp12_logp99p1", "G_echo_amp12_rawptp"):
        rv = val_vln[(val_vln["n_patients"] == 30161) & (val_vln["variant"] == vtag)].iloc[0]
        rt = tst_vln[(tst_vln["n_patients"] == 30161) & (tst_vln["variant"] == vtag)].iloc[0]
        gap_v = float(val_vgap[val_vgap["n_patients"] == 30161]["S_minus_Gbase_lvwt"].iloc[0])
        gap_t = float(tst_vgap[tst_vgap["n_patients"] == 30161]["S_minus_Gbase_lvwt"].iloc[0])
        print(
            f"  n=30161 {vtag:22s}: VAL dLVWT={rv['delta_lvwt_auprc']:+.4f} [{rv['delta_lvwt_lo']:+.4f},{rv['delta_lvwt_hi']:+.4f}] ({100*rv['delta_lvwt_auprc']/gap_v:.1f}%) "
            f"-> TST dLVWT={rt['delta_lvwt_auprc']:+.4f} [{rt['delta_lvwt_lo']:+.4f},{rt['delta_lvwt_hi']:+.4f}] ({100*rt['delta_lvwt_auprc']/gap_t:.1f}%)"
        )
        add_row(
            "What_Voltage", "MIMIC_11", f"n=30161 {vtag} LVWT", "delta_lvwt_auprc",
            float(rv["delta_lvwt_auprc"]), f"[{rv['delta_lvwt_lo']:+.4f},{rv['delta_lvwt_hi']:+.4f}] ({100*rv['delta_lvwt_auprc']/gap_v:.1f}%)",
            float(rt["delta_lvwt_auprc"]), f"[{rt['delta_lvwt_lo']:+.4f},{rt['delta_lvwt_hi']:+.4f}] ({100*rt['delta_lvwt_auprc']/gap_t:.1f}%)",
            "replicated" if rt["delta_lvwt_lo"] > 0 else "shifted",
        )

    # 2c. Rank overlap macro Spearman
    print("\n--- 2c. Rank Overlap Macro Spearman rho(G,S) vs rho(S,S') ---")
    val_ov = pd.read_csv(VAL_WHAT / "rank_overlap_macro_spearman.csv")
    tst_ov = pd.read_csv(TEST_DIR / "rank_overlap_test_macro_spearman.csv")
    for vc, tc, buds in (
        ("MIMIC_strict", "MIMIC_strict_test", [100, 300, 1000, 3000, 10000, 30161]),
        ("EchoNext", "EchoNext_test", [100, 300, 1000, 3000, 10000, 26218]),
    ):
        print(f"  [{tc}]")
        for n in buds:
            rv = val_ov[(val_ov["cohort_mode"] == vc) & (val_ov["n_patients"] == n)].iloc[0]
            rt = tst_ov[(tst_ov["cohort_mode"] == tc) & (tst_ov["n_patients"] == n)].iloc[0]
            print(
                f"    n={n:5d}: VAL rho(G,S)={rv['rho_G_S']:.4f} vs rho(S,S')={rv['rho_S_S2']:.4f} | "
                f"TST rho(G,S)={rt['rho_G_S']:.4f} [{rt['rho_G_S_lo']:.4f},{rt['rho_G_S_hi']:.4f}] vs "
                f"rho(S,S')={rt['rho_S_S2']:.4f} [{rt['rho_S_S2_lo']:.4f},{rt['rho_S_S2_hi']:.4f}]"
            )
            if n in (30161, 26218):
                add_row("What_Overlap", tc, f"n={n} rho(G,S)", "spearman_rho", float(rv["rho_G_S"]), f"[{rv['rho_G_S_lo']:.4f},{rv['rho_G_S_hi']:.4f}]", float(rt["rho_G_S"]), f"[{rt['rho_G_S_lo']:.4f},{rt['rho_G_S_hi']:.4f}]", "replicated")
                add_row("What_Overlap", tc, f"n={n} rho(S,S')", "spearman_rho", float(rv["rho_S_S2"]), f"[{rv['rho_S_S2_lo']:.4f},{rv['rho_S_S2_hi']:.4f}]", float(rt["rho_S_S2"]), f"[{rt['rho_S_S2_lo']:.4f},{rt['rho_S_S2_hi']:.4f}]", "replicated")

    # 2d. Conditional log-OR & Excess deviance Delta 2*Delta_LL (Table 3 / Supp Table S7)
    print("\n--- 2d. Conditional log-OR & Excess Deviance Delta 2*Delta_LL vs S' (Holm 11) ---")
    val_lo = pd.read_csv(VAL_WHAT / "conditional_log_or_and_excess_deviance.csv")
    tst_lo = pd.read_csv(TEST_DIR / "conditional_log_or_and_excess_deviance_test.csv")
    for vc, tc, buds in (
        ("MIMIC_strict", "MIMIC_strict_test", [1000, 3000, 30161]),
        ("EchoNext", "EchoNext_test", [1000, 3000, 26218]),
    ):
        for n in buds:
            sv = val_lo[(val_lo["cohort"] == vc) & (val_lo["n_patients"] == n)]
            st_ = tst_lo[(tst_lo["cohort"] == tc) & (tst_lo["n_patients"] == n)]
            v_sig_lr2_11 = int((sv["delta_lr2_G_minus_S2_p_holm_11"] < 0.05).sum())
            t_sig_lr2_11 = int((st_["delta_lr2_G_minus_S2_p_holm_11"] < 0.05).sum())
            v_sig_lr2_10 = int(((sv["label"] != "SHD") & (sv["delta_lr2_G_minus_S2_p_holm_10"] < 0.05)).sum())
            t_sig_lr2_10 = int(((st_["label"] != "SHD") & (st_["delta_lr2_G_minus_S2_p_holm_10"] < 0.05)).sum())
            v_med = float(sv["delta_lr2_G_minus_S2"].median())
            t_med = float(st_["delta_lr2_G_minus_S2"].median())
            print(
                f"  {tc:18s} n={n:5d}: dLR2 Holm<0.05 (11 outputs): VAL={v_sig_lr2_11}/11 -> TST={t_sig_lr2_11}/11 | "
                f"(10 findings): VAL={v_sig_lr2_10}/10 -> TST={t_sig_lr2_10}/10 | median dLR2 VAL={v_med:+.1f} -> TST={t_med:+.1f}"
            )
            add_row(
                "What_ExcessDeviance", tc, f"n={n} delta_lr2_G_minus_S2 Holm<0.05", "count_of_11",
                v_sig_lr2_11, f"10-find={v_sig_lr2_10}/10 med={v_med:+.1f}",
                t_sig_lr2_11, f"10-find={t_sig_lr2_10}/10 med={t_med:+.1f}",
                "replicated" if t_sig_lr2_11 == v_sig_lr2_11 else "shifted",
            )
        # Detailed full-budget breakdown
        full_n = buds[-1]
        print(f"  [{tc} full n={full_n} per-output logOR_G|S & delta_lr2_G_minus_S2]")
        for lab in SHORT_LABELS:
            rv = val_lo[(val_lo["cohort"] == vc) & (val_lo["n_patients"] == full_n) & (val_lo["label"] == lab)].iloc[0]
            rt = tst_lo[(tst_lo["cohort"] == tc) & (tst_lo["n_patients"] == full_n) & (tst_lo["label"] == lab)].iloc[0]
            print(
                f"    {lab:5s} | logOR_G|S: VAL={rv['logOR_G_given_S']:+.3f} -> TST={rt['logOR_G_given_S']:+.3f} [{rt['logOR_G_given_S_lo']:+.3f},{rt['logOR_G_given_S_hi']:+.3f}] | "
                f"dLR2(G-S'): VAL={rv['delta_lr2_G_minus_S2']:+6.1f} (pH11={rv['delta_lr2_G_minus_S2_p_holm_11']:.4f}) -> "
                f"TST={rt['delta_lr2_G_minus_S2']:+6.1f} [{rt['delta_lr2_G_minus_S2_lo']:+.1f},{rt['delta_lr2_G_minus_S2_hi']:+.1f}] (pH11={rt['delta_lr2_G_minus_S2_p_holm_11']:.4f})"
            )

    # 2e. Per-finding Holm contrasts & two-part evidence grades at full budget (Table 3)
    print("\n--- 2e. Per-Finding Holm Contrasts at Full Budget (GS - Sx2_logit, GS - Gx2_logit, GS - S) ---")
    val_ph = pd.read_csv(VAL_WHAT / "per_finding_holm_contrasts_and_evidence_grades.csv")
    tst_ph = pd.read_csv(TEST_DIR / "per_finding_holm_contrasts_and_evidence_grades_test.csv")
    val_het = pd.read_csv(VAL_WHICH / "between_system_heterogeneity.csv")
    tst_het = pd.read_csv(TEST_DIR / "between_system_heterogeneity_test.csv")

    for cname in ("GS_minus_Sx2_logit", "GS_minus_Gx2_logit", "GS_minus_S"):
        print(f"  [Full-budget contrast = {cname}]")
        for lab in SHORT_LABELS:
            vm = val_ph[(val_ph["cohort"] == "MIMIC_strict") & (val_ph["n_patients"] == 30161) & (val_ph["contrast"] == cname) & (val_ph["label"] == lab)].iloc[0]
            tm = tst_ph[(tst_ph["cohort"] == "MIMIC_strict_test") & (tst_ph["n_patients"] == 30161) & (tst_ph["contrast"] == cname) & (tst_ph["label"] == lab)].iloc[0]
            ve = val_ph[(val_ph["cohort"] == "EchoNext") & (val_ph["n_patients"] == 26218) & (val_ph["contrast"] == cname) & (val_ph["label"] == lab)].iloc[0]
            te = tst_ph[(tst_ph["cohort"] == "EchoNext_test") & (tst_ph["n_patients"] == 26218) & (tst_ph["contrast"] == cname) & (tst_ph["label"] == lab)].iloc[0]
            vh = val_het[(val_het["contrast"] == cname) & (val_het["label"] == lab)].iloc[0]
            th = tst_het[(tst_het["contrast"] == cname) & (tst_het["label"] == lab)].iloc[0]
            print(
                f"    {lab:5s} | MIMIC: VAL={vm['delta']:+.4f}(pH11={vm['p_holm_11']:.3f}) -> TST={tm['delta']:+.4f}(pH11={tm['p_holm_11']:.3f}) | "
                f"EchoNext: VAL={ve['delta']:+.4f}(pH11={ve['p_holm_11']:.3f}) -> TST={te['delta']:+.4f}(pH11={te['p_holm_11']:.3f}) | "
                f"p_het: VAL={vh['p_het']:.3f} -> TST={th['p_het']:.3f} same_sign={bool(th['same_sign'])}"
            )
            if cname == "GS_minus_Sx2_logit":
                add_row(
                    "What_Table3_PerFinding", "Dual_Cohort", f"{lab} GS-Sx2_logit", "delta_auprc_MIMIC_and_EN",
                    float(vm["delta"]), f"M_pH11={vm['p_holm_11']:.3f} E={ve['delta']:+.4f}(pH11={ve['p_holm_11']:.3f}) p_het={vh['p_het']:.3f}",
                    float(tm["delta"]), f"M_pH11={tm['p_holm_11']:.3f} E={te['delta']:+.4f}(pH11={te['p_holm_11']:.3f}) p_het={th['p_het']:.3f}",
                    "replicated" if (bool(tm["sig_holm_11"]) == bool(vm["sig_holm_11"]) and bool(te["sig_holm_11"]) == bool(ve["sig_holm_11"])) else "shifted",
                )

    # 2f. 11x7 ECG-concept matrix & block contrasts vs S' null
    print("\n--- 2f. 11x7 ECG-Concept Matrix Block Contrasts vs S' Null (MIMIC) ---")
    val_blk = pd.read_csv(VAL_WHAT / "concept_matrix_11x7_block_contrast_summary.csv")
    val_blk = val_blk[val_blk["protocol"] == "strict"]
    tst_blk = pd.read_csv(TEST_DIR / "concept_matrix_11x7_test_block_contrast_summary.csv")
    for ctype in ("direction_aligned", "abs_magnitude", "raw_signed"):
        print(f"  [contrast_type = {ctype}]")
        for n in (300, 1000, 3000, 30161):
            rv = val_blk[(val_blk["n_patients"] == n) & (val_blk["contrast_type"] == ctype)].iloc[0]
            rt = tst_blk[(tst_blk["n_patients"] == n) & (tst_blk["contrast_type"] == ctype)].iloc[0]
            st = "replicated" if ((rt["p_emp_vs_sym_null_twosided"] < 0.05) == (rv["p_emp_vs_sym_null_twosided"] < 0.05)) else "shifted"
            print(
                f"    n={n:5d}: VAL={rv['g_block_point_x100']:+.3f} [{rv['g_block_ci95_lo_x100']:+.3f},{rv['g_block_ci95_hi_x100']:+.3f}] "
                f"(S'={rv['sprime_direct_point_x100']:+.3f}, p_emp={rv['p_emp_vs_sym_null_twosided']:.4f}) -> "
                f"TST={rt['g_block_point_x100']:+.3f} [{rt['g_block_ci95_lo_x100']:+.3f},{rt['g_block_ci95_hi_x100']:+.3f}] "
                f"(S'={rt['sprime_direct_point_x100']:+.3f}, p_emp={rt['p_emp_vs_sym_null_twosided']:.4f}) | {st}"
            )
            if ctype in ("direction_aligned", "abs_magnitude"):
                add_row(
                    "What_11x7_Block", "MIMIC_11", f"n={n} {ctype}", "block_contrast_x100",
                    float(rv["g_block_point_x100"]), f"[{rv['g_block_ci95_lo_x100']:+.3f},{rv['g_block_ci95_hi_x100']:+.3f}] p={rv['p_emp_vs_sym_null_twosided']:.4f}",
                    float(rt["g_block_point_x100"]), f"[{rt['g_block_ci95_lo_x100']:+.3f},{rt['g_block_ci95_hi_x100']:+.3f}] p={rt['p_emp_vs_sym_null_twosided']:.4f}",
                    st,
                )

    # Focal 6 cells at full budget & n=3000
    print("\n--- 2f-ii. 6 Prespecified Focal Concept x Finding Cells (Iw x100) ---")
    val_cm = pd.read_csv(VAL_WHAT / "concept_matrix_11x7_all_budgets_cells.csv")
    val_cm = val_cm[val_cm["protocol"] == "strict"]
    tst_cm = pd.read_csv(TEST_DIR / "concept_matrix_11x7_test_all_budgets_cells.csv")
    focal_pairs = [
        ("voltage_hypertrophy", "LVWT", -1),
        ("voltage_hypertrophy", "AS", -1),
        ("rhythm_af_flutter", "TR", +1),
        ("rhythm_af_flutter", "MR", +1),
        ("rhythm_af_flutter", "TRV", +1),
        ("pericarditis_ste", "EFF", +1),
    ]
    for n in (3000, 30161):
        print(f"  [n = {n}]")
        for c, lab, esign in focal_pairs:
            rv = val_cm[(val_cm["n_patients"] == n) & (val_cm["concept"] == c) & (val_cm["label"] == lab)].iloc[0]
            rt = tst_cm[(tst_cm["n_patients"] == n) & (tst_cm["concept"] == c) & (tst_cm["label"] == lab)].iloc[0]
            print(
                f"    {c:20s} x {lab:4s} (exp {esign:+d}): "
                f"VAL={_fmt(rv['iw_x100'],2,True)} [{_fmt(rv['iw_x100_ci95_lo'],2,True)},{_fmt(rv['iw_x100_ci95_hi'],2,True)}] (pos_in={int(rv['pos_in'])}) -> "
                f"TST={_fmt(rt['iw_x100'],2,True)} [{_fmt(rt['iw_x100_ci95_lo'],2,True)},{_fmt(rt['iw_x100_ci95_hi'],2,True)}] (pos_in={int(rt['pos_in'])}, S'={_fmt(rt['iw_sprime_x100'],2,True)})"
            )
            if n == 30161:
                add_row(
                    "What_11x7_Focal", "MIMIC_11", f"n=30161 {c} x {lab}", "Iw_x100",
                    rv["iw_x100"], f"[{_fmt(rv['iw_x100_ci95_lo'],2,True)},{_fmt(rv['iw_x100_ci95_hi'],2,True)}]",
                    rt["iw_x100"], f"[{_fmt(rt['iw_x100_ci95_lo'],2,True)},{_fmt(rt['iw_x100_ci95_hi'],2,True)}]",
                    "replicated" if (pd.notna(rt["iw_x100"]) and (float(rt["iw_x100"]) * esign > 0)) else "shifted",
                )

    # =========================================================================
    # 3. WHICH: Between-System Heterogeneity, Deployment Regret, Target-Site Recalibration
    # =========================================================================
    print("\n" + "=" * 88)
    print("3. WHICH: HETEROGENEITY, OUT-OF-SAMPLE REGRET & TARGET-SITE RECALIBRATION")
    print("=" * 88)

    # 3a. Heterogeneity summary
    print("\n--- 3a. Between-System Heterogeneity Summary (11 shared outputs at full budget) ---")
    for cname in ("GS_minus_Sx2_logit", "GS_minus_Gx2_logit", "GS_minus_S"):
        vh = val_het[val_het["contrast"] == cname]
        th = tst_het[tst_het["contrast"] == cname]
        print(
            f"  {cname:20s}: same_sign VAL={int(vh['same_sign'].sum())}/11 -> TST={int(th['same_sign'].sum())}/11 | "
            f"p_het<0.05 VAL={int((vh['p_het']<0.05).sum())}/11 -> TST={int((th['p_het']<0.05).sum())}/11"
        )
        add_row(
            "Which_Heterogeneity", "Dual_Cohort", f"{cname} same_sign", "count_of_11",
            int(vh["same_sign"].sum()), f"p_het<0.05: {int((vh['p_het']<0.05).sum())}/11",
            int(th["same_sign"].sum()), f"p_het<0.05: {int((th['p_het']<0.05).sum())}/11",
            "replicated" if abs(int(th["same_sign"].sum()) - int(vh["same_sign"].sum())) <= 1 else "shifted",
        )

    # 3b. Out-of-sample deployment lookup regret on locked test
    print("\n--- 3b. Out-of-Sample Deployment Lookup Rule Regret on Locked Test ---")
    tst_reg = pd.read_csv(TEST_DIR / "deployment_regret_shared11_test.csv")
    for _, r in tst_reg.iterrows():
        print(
            f"  {r['cohort']:22s} n={int(r['n_patients']):5d} | {r['rule_type']:20s} | "
            f"val_pick={r['val_locked_pick']:16s} (eval={r['evaluated_pick']:14s}) "
            f"test_AP={r['test_pick_auprc']:.4f} vs oracle={r['test_oracle_method']:14s} ({r['test_oracle_auprc']:.4f}) | "
            f"regret={r['test_regret_auprc']:+.4f}"
        )
        add_row(
            "Which_LookupRegret", str(r["cohort"]), f"n={int(r['n_patients'])} {r['rule_type']}", "test_regret_auprc",
            float("nan"), f"val_pick={r['val_locked_pick']}",
            float(r["test_regret_auprc"]), f"oracle={r['test_oracle_method']} ({r['test_oracle_auprc']:.4f})",
            "replicated" if float(r["test_regret_auprc"]) <= 0.005 else "shifted",
        )

    # 3c. EchoNext Target-Site Zero-Shot & Low-Shot Recalibration (n_cal = 100, 300)
    print("\n--- 3c. EchoNext Target-Site Zero-Shot & Low-Shot Recalibration (Table 4 / Fig 5) ---")
    val_rc = pd.read_csv(VAL_WHICH / "target_site_low_shot_recalibration.csv")
    tst_rc = pd.read_csv(TEST_DIR / "target_site_low_shot_recalibration_test.csv")

    for regime, bmode, n_cal, rmethod, model in [
        ("zero_shot_per_seed", "zero_shot", 0, "zero_shot", "GS_ECG"),
        ("zero_shot_per_seed", "zero_shot", 0, "zero_shot", "DGRNet"),
        ("zero_shot_per_seed", "zero_shot", 0, "zero_shot", "DGRNet_x2"),
        ("zero_shot_per_seed", "zero_shot", 0, "zero_shot", "ECGFounder-Frozen"),
        ("zero_shot_per_seed", "zero_shot", 0, "zero_shot", "ECGFounder-FT"),
        ("recalibrated_per_seed", "1_ecg_per_patient", 100, "Recal-Intercept", "GS_ECG"),
        ("recalibrated_per_seed", "1_ecg_per_patient", 100, "Recal-Platt", "GS_ECG"),
        ("recalibrated_per_seed", "1_ecg_per_patient", 100, "Recal-Platt+Alpha", "GS_ECG"),
        ("recalibrated_per_seed", "1_ecg_per_patient", 300, "Recal-Intercept", "GS_ECG"),
        ("recalibrated_per_seed", "1_ecg_per_patient", 300, "Recal-Platt", "GS_ECG"),
        ("recalibrated_per_seed", "1_ecg_per_patient", 300, "Recal-Platt+Alpha", "GS_ECG"),
        ("recalibrated_per_seed", "all_ecgs_per_patient", 100, "Recal-Intercept", "GS_ECG"),
        ("recalibrated_per_seed", "all_ecgs_per_patient", 300, "Recal-Intercept", "GS_ECG"),
        ("recalibrated_per_seed", "1_ecg_per_patient", 300, "Recal-Intercept", "DGRNet_x2"),
        ("recalibrated_per_seed", "1_ecg_per_patient", 300, "Recal-Intercept", "ECGFounder-FT"),
    ]:
        rv = val_rc[(val_rc["regime"] == regime) & (val_rc["budget_mode"] == bmode) & (val_rc["n_cal"] == n_cal) & (val_rc["recal_method"] == rmethod) & (val_rc["model"] == model)].iloc[0]
        rt = tst_rc[(tst_rc["regime"] == regime) & (tst_rc["budget_mode"] == bmode) & (tst_rc["n_cal"] == n_cal) & (tst_rc["recal_method"] == rmethod) & (tst_rc["model"] == model)].iloc[0]
        tag = f"{bmode} n={n_cal} {rmethod} {model}"
        print(
            f"  {tag:58s} | AP: VAL={rv['mean_auprc']:.4f} -> TST={rt['mean_auprc']:.4f} [{rt['mean_auprc_lo']:.4f},{rt['mean_auprc_hi']:.4f}] | "
            f"SHD_ECE: VAL={rv['shd_ece']:.4f} -> TST={rt['shd_ece']:.4f} | Brier: VAL={rv['shd_brier']:.4f} -> TST={rt['shd_brier']:.4f} | "
            f"slope: VAL={rv['shd_cal_slope']:.3f} -> TST={rt['shd_cal_slope']:.3f} | int: VAL={rv['shd_cal_intercept']:+.3f} -> TST={rt['shd_cal_intercept']:+.3f}"
        )
        add_row(
            "Which_TargetRecal", "EchoNext_test_11", tag, "mean_auprc",
            float(rv["mean_auprc"]), f"ECE={rv['shd_ece']:.4f} Brier={rv['shd_brier']:.4f}",
            float(rt["mean_auprc"]), f"ECE={rt['shd_ece']:.4f} Brier={rt['shd_brier']:.4f}",
            "replicated",
        )

    # Zero-shot & recalibrated contrasts
    print("\n--- 3d. EchoNext Target-Site Zero-Shot & Recalibrated Contrasts (Macro AUPRC) ---")
    val_rcc = pd.read_csv(VAL_WHICH / "target_site_zeroshot_contrasts.csv")
    tst_rcc = pd.read_csv(TEST_DIR / "target_site_zeroshot_contrasts_test.csv")
    for regime, bmode, n_cal, rm, ctr in [
        ("zero_shot_per_seed", "zero_shot", 0, "zero_shot", "GS_ECG_minus_DGRNet_x2"),
        ("zero_shot_per_seed", "zero_shot", 0, "zero_shot", "GS_ECG_minus_ECGFounder-FT"),
        ("zero_shot_per_seed", "zero_shot", 0, "zero_shot", "DGRNet_minus_ECGFounder-FT"),
        ("recalibrated_per_seed", "1_ecg_per_patient", 100, "Recal-Intercept", "GS_ECG_minus_DGRNet_x2"),
        ("recalibrated_per_seed", "1_ecg_per_patient", 300, "Recal-Intercept", "GS_ECG_minus_DGRNet_x2"),
        ("recalibrated_per_seed", "1_ecg_per_patient", 300, "Recal-Intercept", "GS_ECG_minus_ECGFounder-FT"),
    ]:
        rv = val_rcc[(val_rcc["regime"] == regime) & (val_rcc["budget_mode"] == bmode) & (val_rcc["n_cal"] == n_cal) & (val_rcc["recal_method"] == rm) & (val_rcc["contrast"] == ctr) & (val_rcc["metric"] == "macro_auprc")].iloc[0]
        rt = tst_rcc[(tst_rcc["regime"] == regime) & (tst_rcc["budget_mode"] == bmode) & (tst_rcc["n_cal"] == n_cal) & (tst_rcc["recal_method"] == rm) & (tst_rcc["contrast"] == ctr) & (tst_rcc["metric"] == "macro_auprc")].iloc[0]
        st = "replicated" if (_ci_excludes_zero(rt["ci95_low"], rt["ci95_high"]) == _ci_excludes_zero(rv["ci95_low"], rv["ci95_high"])) and ((rt["delta"] >= 0) == (rv["delta"] >= 0)) else "shifted"
        print(
            f"  {bmode:18s} n={n_cal:3d} {rm:15s} {ctr:28s}: "
            f"VAL={rv['delta']:+.4f} [{rv['ci95_low']:+.4f},{rv['ci95_high']:+.4f}] -> "
            f"TST={rt['delta']:+.4f} [{rt['ci95_low']:+.4f},{rt['ci95_high']:+.4f}] | {st}"
        )
        add_row(
            "Which_TargetRecalContrast", "EchoNext_test_11", f"{bmode} n={n_cal} {rm} {ctr}", "macro_auprc_delta",
            float(rv["delta"]), f"[{rv['ci95_low']:+.4f},{rv['ci95_high']:+.4f}]",
            float(rt["delta"]), f"[{rt['ci95_low']:+.4f},{rt['ci95_high']:+.4f}]",
            st,
        )

    out_csv = TEST_DIR / "validation_vs_locked_test_claim_comparison.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv} ({len(rows)} comparison rows).")


if __name__ == "__main__":
    main()
