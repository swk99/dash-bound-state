import argparse,itertools,json,random
p=argparse.ArgumentParser(); p.add_argument('--pilot',action='store_true'); a=p.parse_args(); rng=random.Random(20261221)
conditions=[('E1',w,k,l,1,[1]) for w,k,l in itertools.product([10,30,60,120],[1,100],['L0','L1','L2'])]+[('E2a',30,100,'L1',c,layout) for c,layout in [(1,[1,0,0]),(2,[1,1,0]),(4,[2,1,1]),(6,[2,2,2])]]+[('E2b',30,100,'L1',2,l) for l in [[2,0,0],[1,1,0]]]
for i,(exp,w,k,l,c,layout) in enumerate(conditions):
 for rep in range(1 if a.pilot else 10):
  paths=['A','B1','B2','B3','B4']; rng.shuffle(paths)
  for path in paths: print(json.dumps(dict(run=f'{exp}-{i}-{rep}-{path}',experiment=exp,w=w,k=k,network=l,c=c,layout=layout,repeat=rep,path=path,warm=200,meas=500 if a.pilot else 5000)))
