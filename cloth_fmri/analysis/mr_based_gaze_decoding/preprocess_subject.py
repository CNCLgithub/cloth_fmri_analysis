#!/usr/bin/env python3
import argparse, json, pickle, traceback
from pathlib import Path
import numpy as np
from deepmreye import preprocess

p=argparse.ArgumentParser()
p.add_argument('--input-root',type=Path,required=True)
p.add_argument('--output-root',type=Path,required=True)
p.add_argument('--subject',required=True)
p.add_argument('--aggressive',action='store_true')
a=p.parse_args()
sub=a.subject if a.subject.startswith('sub-') else 'sub-'+a.subject
source=a.input_root/sub
out=a.output_root/sub
out.mkdir(parents=True,exist_ok=True)
files=sorted(source.glob('*space-T1w_desc-preproc_bold.nii.gz'))
if not files: raise SystemExit(f'No matching NIfTI in {source}')
small,big,template,mask,xe,ye,ze=preprocess.get_masks()
    
out.mkdir(parents=True, exist_ok=True)
run_records = []
errors = []

for f in files:
    stem = f.name.removesuffix(".nii.gz")
    target = out / f"mask_{stem}.p"

    if target.is_file() and target.stat().st_size > 0:
        print(f"Skipping existing file: {target.name}", flush=True)
    else:
        print(f"Processing: {f.name}", flush=True)
        preprocess.run_participant(str(f), template, big, small, xe, ye, ze, save_path=out)

    if not target.is_file() or target.stat().st_size == 0:
        raise FileNotFoundError(f"Output missing or empty: {target}")

    run_records.append({"input": str(f), "pickle": str(target), "run_name": stem})  
    
    
if not run_records: raise RuntimeError(f'No successful runs for {sub}: {errors}')
# Build a single participant dataset, matching the official example's no-label path.
processed=a.output_root/'processed_data'; processed.mkdir(exist_ok=True)
dataset=processed/(sub+'no_label')
# save_data creates a dataset file with its own extension; marker records successful runs.
marker=out/'dataset_manifest.json'
if not marker.exists() or len(json.loads(marker.read_text()).get('runs',[]))!=len(run_records):
    data=[]; labels=[]; ids=[]
    for i,r in enumerate(run_records):
        with open(r['pickle'],'rb') as h: x=pickle.load(h)
        x=preprocess.normalize_img(x)
        y=np.zeros((x.shape[3],10,2),dtype=np.float32)
        data.append(x); labels.append(y)
        ids.append(([sub]*len(y),[i]*len(y)))
        r['n_tr']=int(len(y)); r['run_index']=i
    preprocess.save_data(sub+'no_label',data,labels,ids,str(processed),center_labels=False)
    marker.write_text(json.dumps({'subject':sub,'runs':run_records,'errors':errors},indent=2))
else:
    print('Existing dataset manifest:',marker)
print(f'FINISHED {sub}: {len(run_records)} runs, {len(errors)} failures')
if errors: print(json.dumps(errors,indent=2))
