#!/usr/bin/env python3
"""Step 1 v2 inputs: concept strata (broad = original regex; strict = drop hedged statements) for val + T_fusion,
and amplitude strata for T_fusion using the val tertile cut-points. Test split is never read."""
import re, sys, numpy as np, pandas as pd
sys.path.insert(0, 'scripts/knowledge_step1')
from build_strata_mimic import PATTERNS, ptp_amplitude
MM = str(Path(__file__).resolve().parents[2] / 'data' / 'raw' / 'mimic_iv_ecg' / 'machine_measurements.csv')
OUT = 'runs_v2/knowledge_step1/data/'
HEDGE = re.compile(r'possible|probable|consider|cannot rule out|cannot exclude|suggest|questionable|borderline', re.I)

val = pd.read_csv('manifests_v2/val_row_map.csv')
tr = pd.read_csv('manifests_v2/train_row_map.csv')
fidx = np.load('manifests_v2/fusion_indices.npy')
fus = tr.iloc[fidx].reset_index(drop=True)
ids = pd.concat([val.ecg_study_id, fus.ecg_study_id]).unique()
rc = [f'report_{i}' for i in range(18)]
mm = pd.read_csv(MM, usecols=['study_id'] + rc, dtype=str)
mm['study_id'] = mm.study_id.astype(int); mm = mm[mm.study_id.isin(ids)].set_index('study_id')
print('matched val', val.ecg_study_id.isin(mm.index).mean(), 'tfusion', fus.ecg_study_id.isin(mm.index).mean())
stm = mm[rc].fillna('')

def flags(strict):
    out = pd.DataFrame(index=mm.index)
    for k, pat in PATTERNS.items():
        rx = re.compile(pat, re.I)
        hit = np.zeros(len(mm), bool)
        for c in rc:
            col = stm[c].values
            m = np.array([bool(rx.search(t)) and not (strict and HEDGE.search(t)) for t in col])
            hit |= m
        out[k] = hit.astype(int)
    return out

amp_val = pd.read_csv(OUT + 'amp.csv').set_index('study_id').amp
lo, hi = np.percentile(amp_val, [100 / 3, 200 / 3])
wf = np.load('split_outputs_v2/MIMIC_SHD_train_waveforms.npy', mmap_mode='r')
amp_f = np.empty(len(fidx))
order = np.argsort(fidx)
for s in range(0, len(order), 512):
    sel = order[s:s + 512]
    x = np.transpose(np.asarray(wf[fidx[sel], 0]), (0, 2, 1)).astype(np.float64) * 1000.0
    amp_f[sel] = ptp_amplitude(x)
amp_all = pd.concat([amp_val, pd.Series(amp_f, index=fus.ecg_study_id.values)])
amp_all = amp_all[~amp_all.index.duplicated()]
print(f'val tertile cuts {lo:.1f} / {hi:.1f}; T_fusion amp median {np.median(amp_f):.1f}')
for name, strict in [('broad', False), ('strict', True)]:
    f = flags(strict)
    f['VOLT_LOW'] = (amp_all.reindex(f.index) <= lo).astype(int)
    f['VOLT_HIGH'] = (amp_all.reindex(f.index) >= hi).astype(int)
    f.index.name = 'study_id'; f.to_csv(OUT + f'strata_v2_{name}.csv')
    print(name, 'val prevalence:', f.loc[val.ecg_study_id].mean().round(4).to_dict())
pd.DataFrame({'row': np.arange(len(fus)), 'study_id': fus.ecg_study_id, 'subject_id': fus.subject_id}).to_csv(OUT + 'tfusion_ids.csv', index=False)
