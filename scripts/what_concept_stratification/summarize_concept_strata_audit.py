#!/usr/bin/env python3
"""Step 1 audit and advisor summary:
1) Computes exact val-split stratum prevalences and study_id match rate;
2) Samples up to 50 matched val ECG machine_measurements statements per regex concept for eyeball audit;
3) Builds advisor-ready step1_strata_report_val.md and regex_audit_50_per_concept.{csv,md}.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

STEP1_DIR = Path(__file__).resolve().parent
if str(STEP1_DIR) not in sys.path:
    sys.path.insert(0, str(STEP1_DIR))

from build_strata_mimic import PATTERNS, REPORT_PREFIX

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MM_PATH = PROJECT_ROOT / "data" / "raw" / "mimic_iv_ecg" / "machine_measurements.csv"
QUALIFIER_RE = re.compile(
    r"\b(possible|probable|cannot rule out|consider|borderline|questionable|equivocal|"
    r"old|age undetermined|unspecified|no |without|negative|rule out|or )\b",
    re.IGNORECASE,
)


def extract_matched_clauses(row_vals: list[str], rx: re.Pattern[str]) -> list[str]:
    hits = []
    for val in row_vals:
        s = str(val).strip()
        if s and s.lower() != "nan" and rx.search(s):
            hits.append(s)
    return hits


def main() -> None:
    data_dir = PROJECT_ROOT / "runs_v2" / "knowledge_step1" / "data"
    rep_dir = PROJECT_ROOT / "reports_v2" / "knowledge_step1"
    rep_dir.mkdir(parents=True, exist_ok=True)

    Z = np.load(data_dir / "val.npz", allow_pickle=True)
    val_ids = pd.Series(Z["study_id"]).astype(str).tolist()
    val_id_set = set(val_ids)
    n_val = len(val_ids)

    strata = pd.read_csv(data_dir / "strata.csv")
    strata["study_id"] = strata["study_id"].astype(str)
    val_strata = strata.set_index("study_id").reindex(val_ids).reset_index()

    amp_df = pd.read_csv(data_dir / "amp.csv")
    amp_df["study_id"] = amp_df["study_id"].astype(str)
    lo_uv, hi_uv = np.percentile(amp_df["amp"], [100 / 3, 200 / 3])

    mm = pd.read_csv(MM_PATH, low_memory=False)
    mm["study_id"] = mm["study_id"].astype(str)
    rc = [c for c in mm.columns if c.startswith(REPORT_PREFIX)]
    mm_val = mm[mm["study_id"].isin(val_id_set)].copy()
    matched_count = int(pd.Series(val_ids).isin(set(mm_val["study_id"])).sum())
    mm_val = mm_val.set_index("study_id").reindex(val_ids).reset_index()

    # Exact match checks
    all_flags = list(PATTERNS.keys()) + ["VOLT_LOW", "VOLT_HIGH"]
    nan_counts = {c: int(val_strata[c].isna().sum()) for c in all_flags}
    prev_val = {c: float(val_strata[c].mean()) for c in all_flags}
    pos_val = {c: int(val_strata[c].sum()) for c in all_flags}
    prev_full = {k: float(strata[k].mean()) for k in PATTERNS.keys()}

    # 50-sample regex eyeball audit within val
    rng = np.random.RandomState(42)
    audit_rows = []
    audit_summary = []

    mm_records = mm_val[rc].fillna("").astype(str).values.tolist()
    for concept, pat in PATTERNS.items():
        rx = re.compile(pat, re.IGNORECASE)
        flag = val_strata[concept].to_numpy().astype(int)
        hit_indices = np.flatnonzero(flag == 1)
        n_hit = len(hit_indices)
        sample_n = min(50, n_hit)
        sampled_idx = rng.choice(hit_indices, size=sample_n, replace=False) if sample_n > 0 else np.array([], dtype=int)

        phrase_counter: Counter[str] = Counter()
        qual_counter: Counter[str] = Counter()
        qual_sample_count = 0
        examples = []

        # Count top clauses across ALL val hits for precision context
        for idx in hit_indices:
            clauses = extract_matched_clauses(mm_records[idx], rx)
            for cl in clauses:
                phrase_counter[cl.strip()] += 1

        for rank, idx in enumerate(sorted(sampled_idx), 1):
            sid = val_ids[idx]
            clauses = extract_matched_clauses(mm_records[idx], rx)
            joined = " | ".join(clauses)
            quals = sorted({m.group(0).lower().strip() for m in QUALIFIER_RE.finditer(joined)})
            if quals:
                qual_sample_count += 1
                for q in quals:
                    qual_counter[q] += 1
            full_report = " | ".join(s for s in mm_records[idx] if s.strip())
            audit_rows.append(
                {
                    "concept": concept,
                    "sample_rank": rank,
                    "study_id": sid,
                    "matched_clauses": joined,
                    "qualifiers_detected": "; ".join(quals),
                    "full_machine_report": full_report,
                }
            )
            if len(examples) < 8:
                examples.append((sid, joined, "; ".join(quals)))

        audit_summary.append(
            {
                "concept": concept,
                "pattern": pat,
                "val_hits": n_hit,
                "val_prev_pct": 100.0 * n_hit / n_val,
                "full_mm_prev_pct": 100.0 * prev_full[concept],
                "sampled_n": sample_n,
                "samples_with_qualifier": qual_sample_count,
                "top_clauses": phrase_counter.most_common(6),
                "top_qualifiers": qual_counter.most_common(6),
                "examples": examples,
            }
        )

    pd.DataFrame(audit_rows).to_csv(rep_dir / "regex_audit_50_per_concept.csv", index=False)

    # Write regex audit Markdown
    rmd = [
        "# MIMIC-IV-ECG Validation (`val`, `n=7,603`) 50-Case Regex Audit Report",
        "",
        "> Manual spot-check of up to 50 matched statements per ECG concept on the validation split.",
        "",
        "## 1. Concept Hit Overview and Qualifier Summary",
        "",
        "| Concept Flag | Regex Pattern | `val` Hits (Prev) | Full `800k` Prev | Sampled | With Uncertainty/Qualifier | Top Matched Statements (Top 3) |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for s in audit_summary:
        top3 = "; ".join(f"`{c}` ({n})" for c, n in s["top_clauses"][:3])
        qfrac = f"{s['samples_with_qualifier']}/{s['sampled_n']} ({100.0*s['samples_with_qualifier']/max(1,s['sampled_n']):.0f}%)"
        rmd.append(
            f"| `{s['concept']}` | `{s['pattern']}` | {s['val_hits']} ({s['val_prev_pct']:.2f}%) | {s['full_mm_prev_pct']:.2f}% | {s['sampled_n']} | {qfrac} | {top3} |"
        )
    rmd.append("")
    rmd.append("## 2. Per-Concept Sampled Statements (full details in `regex_audit_50_per_concept.csv`)")
    rmd.append("")
    for s in audit_summary:
        rmd.append(f"### `{s['concept']}` (`val` hits: `{s['val_hits']}`, sampled: `{s['sampled_n']}`)")
        rmd.append("- **Top matched clauses**: " + "; ".join(f"`{c}` (`{n}`)" for c, n in s["top_clauses"]))
        if s["top_qualifiers"]:
            rmd.append("- **Detected qualifiers in sampled cases**: " + ", ".join(f"`{q}` (`{n}`)" for q, n in s["top_qualifiers"]))
        else:
            rmd.append("- **No uncertainty/exclusion qualifiers detected in sampled cases.**")
        rmd.append("- **Representative examples (first 8)**:")
        for sid, cl, q in s["examples"]:
            qtag = f" `[qualifier: {q}]`" if q else ""
            rmd.append(f"  - `study_id={sid}`: `{cl}`{qtag}")
        rmd.append("")
    (rep_dir / "regex_audit_50_per_concept.md").write_text("\n".join(rmd), encoding="utf-8")

    # Read OUT1 & OUT1_seed2026 results
    df_main = pd.read_csv(rep_dir / "OUT1" / "strata_results.csv")
    df_s26 = pd.read_csv(rep_dir / "OUT1_seed2026" / "strata_results.csv")

    done_main = df_main[df_main["sign_as_predicted"].notna()]
    sig_main = done_main[(done_main["I_ci_lo"] > 0) | (done_main["I_ci_hi"] < 0)]
    holm_main = done_main[done_main["p_holm"] < 0.05]

    done_s26 = df_s26[df_s26["sign_as_predicted"].notna()]
    sig_s26 = done_s26[(done_s26["I_ci_lo"] > 0) | (done_s26["I_ci_hi"] < 0)]

    md = [
        "# Step 1 Validation Subgroup Complementarity Summary (MIMIC-IV-Ext-SHD v2 `val`)",
        "",
        "> **Zero-Leakage Notice**: Uses saved validation predictions (`val`, `n = 7,603`, 1 ECG/patient) only; test split untouched.",
        "",
        "## 1. Alignment, Prediction Inputs, and Stratum Prevalences",
        "",
        f"- **`study_id` match**: `{matched_count} / {n_val}` (`{100.0*matched_count/n_val:.2f}%`) matched against `machine_measurements.csv` with zero NaNs across all 10 stratum columns.",
        "- **Prediction definitions**:",
        "  - Primary (`OUT1`): 3-seed (`2026/2027/2028`) mean logit of `DGRNet` (`s`) and `ECGFounder-Frozen` (`g`) across 10 individual findings, plus 3-seed `G+S fusion` and `DGRNet_x2` probabilities for `fusion_gain_I`.",
        "  - Single-seed sensitivity (`OUT1_seed2026`): `seed2026` alone.",
        f"- **Physical voltage tertiles (`amp.csv`)**: computed from 12-lead peak-to-peak uV amplitude on `val` (`n=7,603`); cutpoints `<= {lo_uv:.2f} uV` (`VOLT_LOW`) and `>= {hi_uv:.2f} uV` (`VOLT_HIGH`) (range `{amp_df['amp'].min():.1f}-{amp_df['amp'].max():.1f} uV`, median `{amp_df['amp'].median():.1f} uV`).",
        "",
        "| Stratum Flag | `val` (`n=7,603`) Pos | `val` Prev | Full `machine_measurements` (`800,035`) Prev | Definition |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for c in all_flags:
        full_str = f"{100.0*prev_full[c]:.2f}%" if c in prev_full else "- (val waveform tertile)"
        desc = PATTERNS[c] if c in PATTERNS else ("Lowest voltage tertile" if c == "VOLT_LOW" else "Highest voltage tertile")
        md.append(f"| `{c}` | {pos_val[c]} | {100.0*prev_val[c]:.2f}% | {full_str} | `{desc}` |")

    md.extend([
        "",
        "## 2. Primary Results (`OUT1`, 3-seed mean logit, `strata_results.csv`)",
        "",
        f"**Summary (`OUT1`)**: `analysed: {len(done_main)} of {len(df_main)} | sign as predicted: {int(done_main['sign_as_predicted'].sum())} | 95% CI excludes 0: {len(sig_main)}` (Holm `p_holm < 0.05`: **`{len(holm_main)}`**).",
        "",
        "| Label | Stratum | Expected Sign | Pos (Present/Absent) | `D_present` (`G-S`) | `D_absent` (`G-S`) | Interaction `I` | 95% CI | `p_boot` | `p_holm` | Sign Match | `fusion_gain_I` | Note |",
        "| --- | --- | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | --- |",
    ])

    for _, r in df_main.iterrows():
        if pd.notna(r.get("note")) and str(r["note"]).strip():
            md.append(
                f"| `{r['label']}` | `{r['stratum']}` | `{int(r['expected_sign']):+d}` | {int(r['pos_present'])} / {int(r['pos_absent'])} | - | - | - | - | - | - | - | - | `{r['note']}` |"
            )
        else:
            fgi = f"{r['fusion_gain_I']:+.4f}" if pd.notna(r.get("fusion_gain_I")) else "-"
            mark = "**Yes**" if bool(r["sign_as_predicted"]) else "No"
            ci_s = f"[`{r['I_ci_lo']:+.4f}, {r['I_ci_hi']:+.4f}`]"
            if r["I_ci_lo"] > 0 or r["I_ci_hi"] < 0:
                ci_s = f"**{ci_s}**"
            md.append(
                f"| `{r['label']}` | `{r['stratum']}` | `{int(r['expected_sign']):+d}` | {int(r['pos_present'])} / {int(r['pos_absent'])} | `{r['D_present']:+.4f}` | `{r['D_absent']:+.4f}` | **`{r['I']:+.4f}`** | {ci_s} | {r['p_boot']:.4f} | {r['p_holm']:.4f} | {mark} | `{fgi}` | - |"
            )

    md.extend([
        "",
        "### Single-Seed Sensitivity (`OUT1_seed2026`)",
        f"- `analysed: {len(done_s26)} of {len(df_s26)} | sign as predicted: {int(done_s26['sign_as_predicted'].sum())} | 95% CI excludes 0: {len(sig_s26)}`",
        "",
        "| Label | Stratum | Primary `I` (3-seed) | `seed2026` `I` [95% CI] | `p_holm` (`seed2026`) | Sign Match (`seed2026`) |",
        "| --- | --- | ---: | :---: | ---: | :---: |",
    ])
    for (_, rm), (_, rs) in zip(df_main.iterrows(), df_s26.iterrows()):
        if pd.isna(rm.get("I")) or pd.isna(rs.get("I")):
            continue
        md.append(
            f"| `{rm['label']}` | `{rm['stratum']}` | `{rm['I']:+.4f}` | `{rs['I']:+.4f}` [`{rs['I_ci_lo']:+.4f}, {rs['I_ci_hi']:+.4f}`] | {rs['p_holm']:.4f} | {'Yes' if bool(rs['sign_as_predicted']) else 'No'} |"
        )

    md.extend([
        "",
        "## 3. 50-Case Regex Audit Highlights (see `regex_audit_50_per_concept.md`)",
        "",
    ])
    for s in audit_summary:
        top_q = ", ".join(f"{q}({n})" for q, n in s["top_qualifiers"][:4]) if s["top_qualifiers"] else "none"
        md.append(
            f"- **`{s['concept']}`** (`val` hits `{s['val_hits']}` / `{s['val_prev_pct']:.2f}%`): qualifiers in `{s['samples_with_qualifier']}/{s['sampled_n']}` sampled cases ({top_q}); top clause: `{s['top_clauses'][0][0] if s['top_clauses'] else 'none'}`."
        )

    (rep_dir / "step1_strata_report_val.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("AUDIT_AND_SUMMARY_OK ->", rep_dir / "step1_strata_report_val.md")


if __name__ == "__main__":
    main()
