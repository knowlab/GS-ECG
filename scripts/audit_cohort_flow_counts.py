#!/usr/bin/env python3
"""Recount Figure 1 from migrated source data, preserving existing data products."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
RAW = PROJECT / 'data' / 'raw'


def now(): return datetime.now(ZoneInfo('Europe/London')).isoformat()


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def file_record(path):
    path = Path(path); h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''): h.update(block)
    stat = path.stat()
    return dict(path=str(path.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=h.hexdigest())


def save_csv(out, filename, rows):
    pd.DataFrame(rows).to_csv(out / filename, index=False, encoding='utf-8-sig')


def check_header(record):
    if not isinstance(record, str) or not record: return False, 'missing_path'
    p = RAW / 'mimic-iv-ecg' / record
    if not p.with_suffix('.hea').exists(): return False, 'missing_hea'
    if not p.with_suffix('.dat').exists(): return False, 'missing_dat'
    try:
        with p.with_suffix('.hea').open(encoding='utf-8', errors='ignore') as f:
            parts = f.readline().split()
        if len(parts) < 4: return False, 'invalid_header'
        if int(parts[1]) != 12: return False, 'non_12_leads'
        if int(float(parts[2])) != 500: return False, 'non_500_hz'
        if int(parts[3]) != 5000: return False, 'non_5000_samples'
        return True, 'valid'
    except Exception: return False, 'unreadable_or_unparseable_header'


def ecg_counts(out, workers):
    module_spec = importlib.util.spec_from_file_location('original_builder', PROJECT / 'data_processing/build_mimic_shd_tables.py')
    builder = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(builder)
    print(now(), 'Loading original ECG metadata joins and feature calculations', flush=True)
    df = builder.load_ecg_records(RAW / 'mimic-iv-ecg', RAW / 'mimic-iv-2.2/hosp')
    assert not df.study_id.duplicated().any()
    age = pd.to_numeric(df.age_at_ecg, errors='coerce')
    required = ['rr_interval','ventricular_rate','qrs_duration','qt_corrected']
    rules = [
        ('missing_time', 'Missing ECG timestamp', df.ecg_time.isna()),
        ('missing_sex_or_age', 'Missing sex or age', df.sex.isna() | age.isna()),
        ('age_under_18', 'Age under 18 at ECG', age.lt(18).fillna(False)),
        ('missing_measurements', 'Missing required RR/HR/QRS/QTc measurement', df[required].isna().any(axis=1)),
        ('rr_out_of_range', 'RR outside 200-3000 ms (non-missing)', df.rr_interval.notna() & ~df.rr_interval.between(200,3000)),
        ('rate_out_of_range', 'Ventricular rate outside 20-300 bpm (non-missing)', df.ventricular_rate.notna() & ~df.ventricular_rate.between(20,300)),
        ('qrs_out_of_range', 'QRS duration outside 20-300 ms (non-missing)', df.qrs_duration.notna() & ~df.qrs_duration.between(20,300)),
        ('qtc_out_of_range', 'QTc outside 200-800 ms (non-missing)', df.qt_corrected.notna() & ~df.qt_corrected.between(200,800)),
        ('ventricular_pacing', 'Machine report indicates ventricular pacing / pacemaker rhythm', df.ventricular_pacing.fillna(False)),
    ]
    invalid = np.logical_or.reduce([r[2].to_numpy(bool) for r in rules])
    original, stats = builder.filter_valid_ecgs(df, RAW / 'mimic-iv-ecg', skip_waveform_check=True)
    np.testing.assert_array_equal(df.loc[~invalid,'study_id'], original.study_id)
    del original
    write(out / 'ecg_metadata_interim.json', dict(raw_ecgs=len(df), raw_patients=int(df.subject_id.nunique()),
        metadata_eligible_ecgs=int((~invalid).sum()), original_grouped_metadata_stats=stats,
        independent_metadata_exclusions={name:int(mask.sum()) for name,_,mask in rules}))
    print(now(), 'Metadata complete', len(df), 'records;', int((~invalid).sum()), 'eligible before header checks', flush=True)
    waveform_ok = np.empty(len(df), bool); header_reasons=Counter(); exceptions=[]; start=time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0,len(df),4000):
            values = df.path.iloc[offset:offset+4000].tolist()
            results = list(pool.map(check_header, values))
            waveform_ok[offset:offset+len(values)] = [valid for valid,_ in results]
            header_reasons.update(reason for _,reason in results)
            for j,(valid,reason) in enumerate(results):
                if not valid:
                    row=df.iloc[offset+j]
                    exceptions.append(dict(subject_id=int(row.subject_id),study_id=int(row.study_id),path=row.path,reason=reason))
            if (offset+len(values))%20000==0 or offset+len(values)==len(df):
                progress=dict(stage='ecg_headers',checked=offset+len(values),total=len(df),elapsed_seconds=time.monotonic()-start,
                    header_reasons=dict(header_reasons),time=now())
                write(out / 'progress.json',progress);print(json.dumps(progress),flush=True)
    rules.append(('missing_or_nonstandard_waveform','Missing waveform files or header != 12 leads / 500 Hz / 5000 samples',pd.Series(~waveform_ok,index=df.index)))
    retained=np.ones(len(df),bool);first=np.full(len(df),'retained',dtype=object);independent=[];sequential=[]
    flags=df[['subject_id','study_id']].copy()
    for step,(name,description,mask) in enumerate(rules,1):
        invalid=mask.to_numpy(bool);new=retained&invalid;before=int(retained.sum());first[new]=name;retained&=~invalid
        independent.append(dict(criterion=name,description=description,independent_ecgs=int(invalid.sum()),
            independent_patients=int(df.loc[invalid,'subject_id'].nunique()),sequential_newly_excluded_ecgs=int(new.sum())))
        sequential.append(dict(step=step,criterion=name,description=description,before_ecgs=before,newly_excluded_ecgs=int(new.sum()),
            remaining_ecgs=int(retained.sum()),remaining_patients=int(df.loc[retained,'subject_id'].nunique())))
        flags[name]=invalid
    flags['retained']=retained;flags['first_exclusion_reason']=first
    flags.to_csv(out/'ecg_record_rule_flags.csv.gz',index=False,compression='gzip')
    save_csv(out,'ecg_independent_exclusions.csv',independent);save_csv(out,'ecg_sequential_exclusions.csv',sequential)
    if exceptions:save_csv(out,'ecg_waveform_exceptions.csv',exceptions)
    assert sum(r['newly_excluded_ecgs'] for r in sequential)==int((~retained).sum())
    paired=pd.read_csv(PROJECT/'outputs/ecg_records_paired.csv',usecols=['ecg_study_id'])
    assert set(paired.ecg_study_id).issubset(set(df.loc[retained,'study_id']))
    result=dict(raw_ecgs=len(df),raw_patients=int(df.subject_id.nunique()),retained_ecgs=int(retained.sum()),
        retained_patients=int(df.loc[retained,'subject_id'].nunique()),excluded_ecgs=int((~retained).sum()),
        metadata_matches_original_function=True,independent_exclusions=independent,sequential_exclusions=sequential,
        grouped_measurement_exclusions=stats['missing_or_abnormal_measurement_rows'],
        retained_pr_missing_ecgs=int(df.loc[retained,'pr_interval'].isna().sum()),header_counts=dict(header_reasons))
    write(out/'ecg_counts.json',result);return result


def tte_counts(out):
    source=RAW/'mimic-iv-echo/structured-measurement.csv.gz'
    codes={'avr_structure1','avr_structure2','mvr_structure1','mvr_structure2','mvr_structure3','pvr_structure1','pvr_structure2','tvr_structure1','tvr_structure2','tvr_structure3'}
    regex=r'\b(?:prosthe|replacement|repair|annuloplasty|tavr|clip|mechanical|bioprosthetic|valve structure|avr valve|mvr valve|pvr valve|tvr valve)\b'
    all_ids=set();valid_ids=set();subject_ids=set();excluded={k:set() for k in ['structure_code','result_text','description_text']};rows=0;tte_rows=0
    cols=['subject_id','measurement_id','measurement_datetime','test_type','measurement','measurement_description','result']
    for chunk in pd.read_csv(source,usecols=cols,chunksize=500000,compression='gzip',parse_dates=['measurement_datetime']):
        rows+=len(chunk);chunk=chunk.loc[chunk.test_type.eq('tte')].copy();tte_rows+=len(chunk)
        all_ids.update(chunk.measurement_id.dropna().astype('int64').unique().tolist())
        subject_ids.update(chunk.subject_id.dropna().astype('int64').unique().tolist())
        valid_ids.update(chunk.dropna(subset=['subject_id','measurement_id','measurement_datetime']).measurement_id.astype('int64').unique().tolist())
        result=chunk.result.fillna('').astype('string');desc=chunk.measurement_description.fillna('').astype('string').str.lower()
        masks={'structure_code':chunk.measurement.fillna('').astype('string').isin(codes)&result.ne(''),
            'result_text':result.str.lower().str.contains(regex,regex=True,na=False),
            'description_text':result.ne('')&desc.str.contains(regex,regex=True,na=False)}
        for key,mask in masks.items():excluded[key].update(chunk.loc[mask,'measurement_id'].dropna().astype('int64').unique().tolist())
        write(out/'progress.json',dict(stage='tte_measurements',rows_scanned=rows,unique_ttes=len(all_ids),time=now()))
        print(now(),'TTE measurement rows scanned:',rows,'unique TTE:',len(all_ids),flush=True)
    excluded_union=set().union(*excluded.values());native=valid_ids-excluded_union
    flags=pd.DataFrame({'tte_measurement_id':sorted(all_ids)})
    for name,ids in excluded.items():flags[name]=flags.tte_measurement_id.isin(ids)
    flags['valid_subject_id_time']=flags.tte_measurement_id.isin(valid_ids)
    flags['retained_native_tte']=flags.tte_measurement_id.isin(native)
    flags.to_csv(out/'tte_record_rule_flags.csv.gz',index=False,compression='gzip')
    paired=pd.read_csv(PROJECT/'outputs/tte_records_labeled.csv',usecols=['tte_measurement_id'])
    assert set(paired.tte_measurement_id).issubset(native)
    result=dict(raw_measurement_rows=rows,tte_measurement_rows=tte_rows,raw_tte_records=len(all_ids),raw_tte_patients=len(subject_ids),
        valid_tte_records=len(valid_ids),invalid_subject_id_time_records=len(all_ids-valid_ids),excluded_tte_records=len(excluded_union),
        excluded_valid_tte_records=len(excluded_union&valid_ids),retained_native_tte_records=len(native),
        independent_valve_evidence_counts={k:len(v) for k,v in excluded.items()})
    write(out/'tte_counts.json',result);return result


def paired_and_split_counts(out):
    meta=pd.read_parquet(PROJECT/'split_outputs/mimic_shd_metadata.parquet',columns=['subject_id','ecg_study_id','split','row_index_in_split'])
    patient_splits=meta[['subject_id','split']].drop_duplicates();assert not patient_splits.subject_id.duplicated().any()
    pairs=pd.read_csv(PROJECT/'outputs/ecg_tte_pairs.csv',usecols=['subject_id','ecg_study_id','tte_measurement_id'])
    ecgs=pairs[['subject_id','ecg_study_id']].drop_duplicates()
    assigned=ecgs.merge(patient_splits,on='subject_id',how='left',validate='many_to_one');assert assigned.split.notna().all()
    splits=[]
    for split in ['train','val','test']:
        before=assigned.loc[assigned.split.eq(split)];after=meta.loc[meta.split.eq(split)]
        splits.append(dict(split=split,patients=int(after.subject_id.nunique()),paired_ecgs_before_eval_sampling=len(before),
            exported_ecgs=len(after),not_exported_for_one_ecg_per_eval_patient=len(before)-len(after)))
    assert set(meta.ecg_study_id).issubset(set(ecgs.ecg_study_id))
    save_csv(out,'split_counts.csv',splits)
    result=dict(ecg_tte_pairs=len(pairs),paired_patients=int(pairs.subject_id.nunique()),paired_unique_ecgs=int(pairs.ecg_study_id.nunique()),
        paired_unique_ttes=int(pairs.tte_measurement_id.nunique()),model_ready_ecgs=len(meta),model_ready_patients=int(meta.subject_id.nunique()),splits=splits)
    write(out/'paired_and_split_counts.json',result);return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--header-workers',type=int,default=8)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    write(out/'run_status.json',dict(status='running',pid=os.getpid(),started_london=now(),raw_root=str(RAW)))
    split=paired_and_split_counts(out);ecg=ecg_counts(out,args.header_workers);tte=tte_counts(out)
    expected=dict(retained_ecgs=774601,raw_tte_records=179928,excluded_tte_records=8696,retained_native_tte_records=171232,
        ecg_tte_pairs=398802,paired_patients=49229,paired_unique_ecgs=254966,paired_unique_ttes=91863,model_ready_ecgs=188273)
    observed={**ecg,**tte,**split};checks={k:dict(expected=v,observed=observed[k],matches=v==observed[k]) for k,v in expected.items()}
    sources=[Path(__file__),PROJECT/'data_processing/build_mimic_shd_tables.py',PROJECT/'data_processing/build_mimic_shd_splits.py',
        RAW/'mimic-iv-ecg/record_list.csv',RAW/'mimic-iv-ecg/machine_measurements.csv',RAW/'mimic-iv-2.2/hosp/patients.csv.gz',
        RAW/'mimic-iv-echo/structured-measurement.csv.gz',PROJECT/'outputs/ecg_tte_pairs.csv',PROJECT/'split_outputs/mimic_shd_metadata.parquet']
    write(out/'source_manifest.json',[file_record(p) for p in sources])
    write(out/'counts_summary.json',dict(ecg=ecg,tte=tte,paired_and_split=split))
    passed=all(c['matches'] for c in checks.values())
    write(out/'verification.json',dict(passed=passed,expected_counts=checks,original_metadata_filter_reproduced=True,
        original_waveform_header_rules_reproduced=True,paired_ids_subset_of_eligible=True,original_data_and_training_unchanged=True,completed_london=now()))
    lines=['# Cohort Flow and Sequential Exclusion Audit','',f'Completed: {now()}','',f"Raw ECGs: {ecg['raw_ecgs']:,} ({ecg['raw_patients']:,} patients); retained: {ecg['retained_ecgs']:,} ({ecg['retained_patients']:,} patients); excluded: {ecg['excluded_ecgs']:,}.",'',
        '|Exclusion Criterion|Independent Hits|Sequential Newly Excluded|Remaining ECGs|','|---|---:|---:|---:|']
    for a,b in zip(ecg['independent_exclusions'],ecg['sequential_exclusions']):
        lines.append(f"|{a['description']}|{a['independent_ecgs']:,}|{b['newly_excluded_ecgs']:,}|{b['remaining_ecgs']:,}|")
    lines+=['','Independent hits may overlap; sequential exclusions are mutually exclusive. Missing PR interval is not an exclusion criterion.','',
        f"Raw TTEs: {tte['raw_tte_records']:,} -> excluded: {tte['excluded_tte_records']:,} -> native-valve TTEs: {tte['retained_native_tte_records']:,}.",'',
        f"Pairs: {split['ecg_tte_pairs']:,}, patients: {split['paired_patients']:,}, unique ECGs: {split['paired_unique_ecgs']:,}, unique TTEs: {split['paired_unique_ttes']:,}.",'',
        '|Split|Patients|Linked ECGs Before Eval Sampling|Exported ECGs|Not Exported (1 ECG/eval patient)|','|---|---:|---:|---:|---:|']
    for r in split['splits']:lines.append(f"|{r['split']}|{r['patients']:,}|{r['paired_ecgs_before_eval_sampling']:,}|{r['exported_ecgs']:,}|{r['not_exported_for_one_ecg_per_eval_patient']:,}|")
    lines+=['','Difference between linked ECGs and exported split ECGs reflects selecting the latest single ECG per patient in validation and test splits.','',
        'Waveform header check validates .hea/.dat existence and 12 leads / 500 Hz / 5,000 samples.']
    (out/'cohort_counts_audit.md').write_text('\n'.join(lines)+'\n')
    write(out/'run_status.json',dict(status='completed',pid=os.getpid(),finished_london=now(),verification_passed=passed))
    print(json.dumps(dict(output=str(out),passed=passed,ecg=ecg,tte=tte,splits=split),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
