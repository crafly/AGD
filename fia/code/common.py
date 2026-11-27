from pathlib import Path
import json,hashlib,platform,sys
import numpy as np,pandas as pd,yaml
ROOT=Path(__file__).resolve().parents[1]
CFG=yaml.safe_load((ROOT/'config.yaml').read_text())
FACTORS=CFG['factors'];METRICS=['Mode','Shannon','CE','Gini']
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def write_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)));tmp.replace(path)
def rng(stage,factor,replicate):
 # Independent repeat-addressable Philox streams; never Python hash / worker index.
 return np.random.Generator(np.random.Philox(np.random.SeedSequence([int(CFG['seed']),stage,factor,replicate])))
def load_data():return pd.read_parquet(ROOT/'data/processed/plots.parquet')
def core_config_hash():
 # Repeat IDs determine individual draws, so a shorter FD run can reuse its
 # corresponding original batches. All other core settings must still match.
 snapshot=ROOT/'metadata/config_before_swmi_20261013.yaml'
 if snapshot.exists():
  original=yaml.safe_load(snapshot.read_text());core=dict(CFG)
  core.pop('swmi',None);core['extra_swmi']=original['extra_swmi']
  core['permutations']=original['permutations']
  if core==original:return sha(snapshot)
 return sha(ROOT/'config.yaml')
def encoding(d):
 yc=np.sort(d.Y_FTG.unique());y=np.searchsorted(yc,d.Y_FTG).astype(np.int64)
 labels={f:pd.factorize(d[f],sort=True)[0].astype(np.int64) for f in FACTORS}
 import itertools
 pairs=list(itertools.combinations(FACTORS,2))
 for a,b in pairs:labels[a+'__'+b]=pd.factorize(pd.MultiIndex.from_frame(d[[a,b]]),sort=True)[0].astype(np.int64)
 return yc,y,labels,pairs
