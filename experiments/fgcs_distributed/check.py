import sys,pathlib,json,pandas as pd
root=pathlib.Path(sys.argv[1]); prefix=sys.argv[2]; base=None
for path in ['A','B1','B2','B3','B4']:
 files=list(root.glob(f'{prefix}-{path}-*.parquet')); assert files,path
 d=pd.concat([pd.read_parquet(f) for f in files]).sort_values('sequence'); assert d.success.all(),path
 assert not d.sequence.duplicated().any(),path
 for f in files: assert json.loads(f.with_suffix('.json').read_text())['state_correct'],str(f)
 result=d[['sequence','stream','tick','yhat','stage2_fired']].reset_index(drop=True)
 if base is None: base=result
 else: pd.testing.assert_frame_equal(base,result)
print('Prediction, gate and final-state checks passed')
