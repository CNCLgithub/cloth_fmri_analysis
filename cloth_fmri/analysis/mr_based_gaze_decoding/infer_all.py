#!/usr/bin/env python3
import argparse, json, pickle
from pathlib import Path
import numpy as np
from deepmreye import train
from deepmreye.util import data_generator, model_opts

p=argparse.ArgumentParser()
p.add_argument('--output-root',type=Path,required=True)
p.add_argument('--weights',type=Path,required=True)
a=p.parse_args()


if not a.weights.is_file(): raise SystemExit(f'Missing weights: {a.weights}')
processed=a.output_root/'processed_data'
datasets=sorted(str(f) for f in processed.iterdir() if 'no_label' in f.name and f.is_file())
if not datasets: raise SystemExit(f'No participant datasets found in {processed}')
print('Datasets:',datasets,flush=True)

generators=data_generator.create_generators(datasets,datasets)
generators=(*generators,datasets,datasets)
opts=model_opts.get_opts()
model, model_inference=train.train_model(dataset='example_data', generators=generators,opts=opts,return_untrained=True)
model_inference.load_weights(str(a.weights))
evaluation,scores=train.evaluate_model(dataset='example_data',model=model_inference,generators=generators,
                                       save=False,model_path=str(a.output_root),model_description='',
                                       verbose=2,percentile_cut=80)

result_dir=a.output_root/'predictions';result_dir.mkdir(exist_ok=True)
with open(result_dir/'evaluation_raw.pkl','wb') as h: pickle.dump(evaluation,h)
for key,result in evaluation.items():
    if 'pred_y' not in result:
        print('NO pred_y for',key,'keys:',list(result));continue
    arr=np.asarray(result['pred_y'])
    # preserve raw output dimensionality, including sub-TR samples
    name=Path(str(key)).name.replace('/','_')
    np.save(result_dir/(name+'_pred_y.npy'),arr)
    print('SAVED',name,arr.shape,flush=True)
print('WARNING: dummy labels were used. Scores against zero labels are not gaze accuracy.')
