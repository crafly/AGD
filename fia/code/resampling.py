"""Repeat-addressable, paired row resampling and actual label permutations."""
from common import *
from statistics import scores,table,details,srs_local,srs_native,interaction
from scipy import sparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import itertools,time,os
from functools import lru_cache
ALL_METRICS=METRICS+['RN','BN','SRS_D','SRS_SE']

@lru_cache(maxsize=1)
def fingerprint():return sha(ROOT/'data/processed/plots.parquet')+'_'+core_config_hash()

def batch_file(kind,start,end):return ROOT/f'checkpoints/{kind}_{start:05d}_{end:05d}.npz'

def load_batch(p):
 if not p.exists():return None
 with np.load(p) as z:
  assert str(z['fingerprint'])==fingerprint(),'Checkpoint dataset/config mismatch'
  return z['values'].copy()

def save_batch(p,x):
 tmp=str(p)+'.tmp.npz';np.savez_compressed(tmp,values=x,fingerprint=fingerprint());Path(tmp).replace(p)

def fd():
 d=load_data();yc,y,labels,pairs=encoding(d);k=len(yc);J=int(CFG['permutations']);assert J>=1000
 graph=sparse.load_npz(ROOT/f'data/processed/neighborhoods_k{CFG["graph_primary_k"]}.npz');ptr=graph.indptr.astype(np.int64);inds=graph.indices.astype(np.int64)
 # Compile before threads, and verify exactly the same native routine as the hand graph.
 scores(table(labels[FACTORS[0]],y,k));srs_native(srs_local(ptr,inds,labels[FACTORS[0]],y))
 obs={};components=[]
 for f in FACTORS:
  a=table(labels[f],y,k);det=details(a);v=np.r_[scores(a),srs_native(srs_local(ptr,inds,labels[f],y))];obs[f]=v;components.append(dict(factor=f,**{q:r for q,r in det.items() if q!='scores'}))
 pd.DataFrame(components).to_csv(ROOT/'results/fd/observed_components.csv',index=False)
 block=int(CFG['checkpoint_batch']);tasks=[(fi,start,min(start+block,J)) for fi in range(len(FACTORS)) for start in range(0,J,block)]
 def run(t):
  fi,start,end=t;f=FACTORS[fi];p=batch_file('fd_'+f,start,end);x=load_batch(p)
  if x is None:
   x=np.empty((end-start,8));s=labels[f]
   for j in range(start,end):
    sp=rng(1,fi,j).permutation(s)
    x[j-start,:6]=scores(table(sp,y,k));x[j-start,6:]=srs_native(srs_local(ptr,inds,sp,y))
   save_batch(p,x)
  return fi,start,end,x
 arr=np.empty((len(FACTORS),J,8));done=0;t0=time.time()
 with ThreadPoolExecutor(max_workers=int(os.getenv('FIA_ADGD_WORKERS',CFG['workers']))) as ex:
  for fut in as_completed([ex.submit(run,t) for t in tasks]):
   fi,start,end,x=fut.result();arr[fi,start:end]=x;done+=end-start
   if done%1000==0:print('FD done',done,'/',len(FACTORS)*J,'seconds',round(time.time()-t0),flush=True)
 np.savez_compressed(ROOT/'results/fd/permutation_replicates.npz',values=arr,factors=np.array(FACTORS),metrics=np.array(ALL_METRICS),repeat_ids=np.arange(J),seed=CFG['seed'],stage=1)
 rows=[]
 for fi,f in enumerate(FACTORS):
  for mi,m in enumerate(ALL_METRICS):
   x=arr[fi,:,mi];v=obs[f][mi];tail='lower' if m=='SRS_SE' else 'upper';count=int(np.count_nonzero(x<=v if tail=='lower' else x>=v));p=(count+1)/(J+1)
   row=dict(factor=f,metric=m,observed=float(v),k=count,J=J,p=p,significant=p<CFG['alpha'],tail=tail,permutation_mean=float(x.mean()),permutation_sd=float(x.std(ddof=1)),permutation_q05=float(np.quantile(x,.05)),permutation_q50=float(np.quantile(x,.5)),permutation_q95=float(np.quantile(x,.95)),observed_minus_reference=float(v-x.mean()),stream=f'Philox SeedSequence({CFG["seed"]},1,{fi},repeat_id)',null_hypothesis='random stratum labels at fixed Y, nodes and graph; fixed stratum sizes',interpretation='local explanatory-power spatial variation diagnostic' if m=='SRS_SE' else 'upper-tail strength relative to random stratification')
   if mi<4:
    cmp=components[fi];row['raw_statistic']=cmp['C_'+m];row['normalization_denominator']=1. if m=='Mode' else cmp['H_Y' if m=='Shannon' else 'G_Y']
   if mi>=4:
    cmp=components[fi]
    if m=='RN':row['raw_statistic']=float(v*cmp['H_Y']);row['normalization_denominator']=cmp['H_Y']
    elif m=='BN':row['raw_statistic']=float(obs[f][4]);row['normalization_denominator']=cmp['H_S']
    elif m=='SRS_D':row['raw_statistic']=float(v*len(d));row['normalization_denominator']=len(d)
    else:row['raw_statistic']=float(v);row['normalization_denominator']=1.
   rows.append(row)
 result=pd.DataFrame(rows);result[result.metric.isin(METRICS)].to_csv(ROOT/'results/fd/fd.csv',index=False);result[~result.metric.isin(METRICS)].to_csv(ROOT/'results/baselines/fd.csv',index=False)
 maxerr=float(np.max(np.abs(arr[:,:,1]-arr[:,:,4])));write_json(ROOT/'metadata/rn_consistency.json',dict(observed_max_abs=max(abs(obs[f][1]-obs[f][4]) for f in FACTORS),permutation_max_abs=maxerr,equivalent=maxerr<CFG['equality_tolerance'],implementation='RN direct sum p(s,y)*log2[p(s,y)/(p(s)p(y))]/H(Y); Shannon conditional-entropy reduction'))
 write_json(ROOT/'metadata/fd_completed.json',dict(factors=FACTORS,permutations_per_factor=J,metrics=ALL_METRICS,actual_repeat_ids=[0,J-1],checkpoint_batches=len(tasks)))

def bootstrap():
 d=load_data();yc,y,labels,pairs=encoding(d);names=list(labels);k=len(yc);n=len(y);B=int(CFG['bootstrap_replicates']);assert B>=10000
 # All ten tables derive from one shared vector of row multiplicities per repeat.
 cellcodes={f:s*k+y for f,s in labels.items()};ncells={f:(int(labels[f].max())+1)*k for f in names}
 obs=np.stack([scores(table(labels[f],y,k)) for f in names]);block=int(CFG['checkpoint_batch']);tasks=[(start,min(start+block,B)) for start in range(0,B,block)]
 def run(t):
  start,end=t;p=batch_file('bootstrap',start,end);x=load_batch(p)
  if x is None:
   x=np.empty((end-start,len(names),6))
   for j in range(start,end):
    idx=rng(2,0,j).integers(0,n,size=n);weights=np.bincount(idx,minlength=n)
    for fi,f in enumerate(names):
     a=np.bincount(cellcodes[f],weights=weights,minlength=ncells[f]).reshape(-1,k).astype(np.int64);x[j-start,fi]=scores(a)
   save_batch(p,x)
  return start,end,x
 arr=np.empty((B,len(names),6));done=0;t0=time.time()
 with ThreadPoolExecutor(max_workers=int(os.getenv('FIA_ADGD_WORKERS',CFG['workers']))) as ex:
  for fut in as_completed([ex.submit(run,t) for t in tasks]):
   start,end,x=fut.result();arr[start:end]=x;done+=end-start
   if done%1000==0:print('BOOTSTRAP',done,'/',B,'seconds',round(time.time()-t0),flush=True)
 np.savez_compressed(ROOT/'results/ed/bootstrap_replicates.npz',values=arr,stratifications=np.array(names),metrics=np.array(METRICS+['RN','BN']),repeat_ids=np.arange(B),seed=CFG['seed'],stage=2)
 q=CFG['bootstrap_quantiles'];assert q==[CFG['alpha'],1-CFG['alpha']]
 individual=[]
 for fi,f in enumerate(names):
  for mi,m in enumerate(METRICS+['RN','BN']):
   lo,hi=np.quantile(arr[:,fi,mi],q,method='linear')
   individual.append(dict(factor=f,metric=m,observed=obs[fi,mi],lower=lo,upper=hi,B=B,interval_label=CFG['bootstrap_interval_label']))
 individual=pd.DataFrame(individual)
 individual[individual.metric.isin(METRICS)].to_csv(ROOT/'results/fd/bootstrap_intervals.csv',index=False)
 individual[~individual.metric.isin(METRICS)].to_csv(ROOT/'results/baselines/rn_bn_bootstrap_intervals.csv',index=False)

 ed=[];ids=[];baseline_ed=[];delta_array=[]
 def interval(v):return np.quantile(v,q,method='linear')
 for a,b in pairs:
  ia=names.index(a);ib=names.index(b);ic=names.index(a+'__'+b)
  for mi,m in enumerate(METRICS+['RN','BN']):
   delta=arr[:,ia,mi]-arr[:,ib,mi];lo,hi=interval(delta)
   r=dict(factor1=a,factor2=b,metric=m,observed=obs[ia,mi]-obs[ib,mi],lower=lo,upper=hi,support=a if lo>0 else b if hi<0 else 'not_demonstrated',B=B,quantile_lower=q[0],quantile_upper=q[1],interval_label=CFG['bootstrap_interval_label'])
   (ed if mi<4 else baseline_ed).append(r)
   if mi>=4:continue
   s1,s2,s12=obs[ia,mi],obs[ib,mi],obs[ic,mi];typ,boundary=interaction(s1,s2,s12,CFG['equality_tolerance'])
   ds=np.stack([arr[:,ic,mi]-np.minimum(arr[:,ia,mi],arr[:,ib,mi]),arr[:,ic,mi]-np.maximum(arr[:,ia,mi],arr[:,ib,mi]),arr[:,ic,mi]-arr[:,ia,mi]-arr[:,ib,mi]],axis=1);ci=np.quantile(ds,q,axis=0,method='linear');delta_array.append(ds)
   supports=[]
   if ci[1,0]<0:supports.append('NW')
   if ci[0,0]>0 and ci[1,1]<0:supports.append('UW')
   if ci[0,1]>0 and ci[1,2]<0:supports.append('BE')
   if ci[0,2]>0:supports.append('NE')
   # Equality can be established structurally by equality of partitions, not by a CI covering zero.
   struct='fine_partition_equals_joint' if (a,b) in [('STATE','UNIT'),('ECO_DIV','ECO_PROV')] else ''
   r=dict(factor1=a,factor2=b,metric=m,S1=s1,S2=s2,S12=s12,MIN=min(s1,s2),MAX=max(s1,s2),SUM=s1+s2,point_type=typ,boundary_flags=boundary,bootstrap_type_support='|'.join(supports) or 'not_demonstrated',structural_equality=struct,B=B,quantile_lower=q[0],quantile_upper=q[1],interval_label=CFG['bootstrap_interval_label'])
   for j,term in enumerate(['dMIN','dMAX','dSUM']):r[term+'_lower']=ci[0,j];r[term+'_upper']=ci[1,j]
   ids.append(r)
 pd.DataFrame(ed).to_csv(ROOT/'results/ed/ed.csv',index=False);pd.DataFrame(ids).to_csv(ROOT/'results/id/id.csv',index=False);pd.DataFrame(baseline_ed).to_csv(ROOT/'results/baselines/rn_bn_ed.csv',index=False)
 np.savez_compressed(ROOT/'results/id/id_difference_replicates.npz',values=np.stack(delta_array,axis=1),terms=np.array(['dMIN','dMAX','dSUM']),row_labels=np.array([a+'__'+b+'__'+m for a,b in pairs for m in METRICS]))
 nesting={}
 for coarse,fine in [('STATE','UNIT'),('ECO_DIV','ECO_PROV')]:
  i=names.index(fine);j=names.index(coarse+'__'+fine);err=float(np.nanmax(np.abs(arr[:,i]-arr[:,j])));nesting[coarse+'__'+fine]=dict(max_abs=err,passed=err<CFG['equality_tolerance'])
 rnerr=float(np.max(np.abs(arr[:,:,1]-arr[:,:,4])));write_json(ROOT/'metadata/bootstrap_completed.json',dict(B=B,actual_repeat_ids=[0,B-1],row_resampling_paired=True,all_tables_same_multiplicities=True,quantiles=q,interval_label=CFG['bootstrap_interval_label'],nested_checks=nesting,rn_max_abs=rnerr))
if __name__=='__main__':
 import sys
 {'fd':fd,'bootstrap':bootstrap}[sys.argv[1]]()
