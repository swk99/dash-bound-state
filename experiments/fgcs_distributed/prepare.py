import argparse, pathlib, re, hashlib, json
import numpy as np
import pandas as pd
import config
p=argparse.ArgumentParser(); p.add_argument('directory'); p.add_argument('--train-fraction',type=float,required=True); p.add_argument('--output',default='workload.npz'); a=p.parse_args()
files=sorted(pathlib.Path(a.directory).glob('flush_*.parquet'),key=lambda f:int(re.fullmatch(r'flush_(\d+)',f.stem)[1]))
if not files: raise ValueError('no input files')
df=pd.concat([pd.read_parquet(f,columns=['sec',*config.FEATURE_COLS]) for f in files],ignore_index=True)
df['sec']=pd.to_datetime(df.sec,utc=True); df=df.sort_values('sec',kind='stable')
if df.sec.isna().any() or df.sec.duplicated().any(): raise ValueError('missing or duplicate timestamps')
x=df[config.FEATURE_COLS].to_numpy(dtype=np.float32)
if not np.isfinite(x).all(): raise ValueError('nonfinite features')
if not 0<a.train_fraction<1: raise ValueError('invalid split')
cut=int(len(x)*a.train_fraction)+30
if cut>=len(x): raise ValueError('empty test')
np.savez(a.output,x=x[cut:],sec=df.sec.astype('int64').to_numpy()[cut:])
manifest=dict(files=len(files),rows=len(x),test_rows=len(x)-cut,train_fraction=a.train_fraction,purge=30,features=config.FEATURE_COLS,sha256=hashlib.sha256(pathlib.Path(a.output).read_bytes()).hexdigest(),gaps=int((df.sec.diff()>pd.Timedelta(seconds=1)).sum()))
pathlib.Path(a.output+'.json').write_text(json.dumps(manifest,indent=2)); print(manifest)
