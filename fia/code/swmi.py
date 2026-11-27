"""Zhang et al. 2026 SWMI, pp3-4 equations (2)-(12), fixed point graph.

The graph is the existing union-symmetric spherical kNN graph, with spatial
lag order 1. It excludes centers. Every permutation recomputes joint-label
matching weights, the weighted joint distribution and both marginals.
"""
from common import *
from numba import njit
from scipy import sparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse, os, time

OUTPUTS=['Q_SWMI','I_w_bits','H_w_Y_bits','H_w_S_bits','H_w_joint_bits',
         'total_spatial_weight','positive_weight_nodes','isolated_nodes']
PAPER_SHA='09ee3b5b29562aa6393f2390b929ecffd89b80f8e7f85ba7fe33ba36d4610eca'

@njit(cache=True,nogil=True)
def local_weights(ptr,inds,s,y):
 n=len(s);weights=np.empty(n)
 for u in range(n):
  lo=ptr[u];hi=ptr[u+1];matched=0
  if hi==lo:weights[u]=np.nan;continue
  for j in range(lo,hi):
   v=inds[j]
   if s[v]==s[u] and y[v]==y[u]:matched+=1
  weights[u]=matched/(hi-lo)
 return weights

@njit(cache=True,nogil=True)
def weighted_scores(ptr,inds,s,y,n_strata,n_categories):
 # Count weighted joint cells directly; no frozen weights or unweighted H(Y).
 counts=np.zeros((n_strata,n_categories));z=0.;positive=0;isolated=0
 for u in range(len(s)):
  lo=ptr[u];hi=ptr[u+1];matched=0
  if lo==hi:isolated+=1;continue
  for j in range(lo,hi):
   v=inds[j]
   if s[v]==s[u] and y[v]==y[u]:matched+=1
  weight=matched/(hi-lo)
  counts[s[u],y[u]]+=weight;z+=weight
  if weight>0:positive+=1
 out=np.full(8,np.nan);out[5]=z;out[6]=positive;out[7]=isolated
 if isolated>0 or z==0:return out
 mx=np.zeros(n_strata);my=np.zeros(n_categories);hj=0.
 for i in range(n_strata):
  for j in range(n_categories):
   p=counts[i,j]/z;mx[i]+=p;my[j]+=p
   if p>0:hj-=p*np.log2(p)
 hx=0.;hy=0.;mi=0.
 for p in mx:
  if p>0:hx-=p*np.log2(p)
 for p in my:
  if p>0:hy-=p*np.log2(p)
 # Direct mutual information avoids subtracting three nearby entropies.
 for i in range(n_strata):
  for j in range(n_categories):
   p=counts[i,j]/z
   if p>0:mi+=p*np.log2(p/(mx[i]*my[j]))
 out[1]=mi;out[2]=hy;out[3]=hx;out[4]=hj
 if hy>0:out[0]=mi/hy
 return out

def reason(v):
 if v[7]>0:return 'isolated_node_neighborhood_undefined'
 if v[5]==0:return 'total_spatial_weight_zero'
 if v[2]==0:return 'weighted_target_entropy_zero'
 return ''

def config_check():
 assert CFG['extra_swmi'] is True
 c=CFG['swmi']
 assert c['paper_sha256']==PAPER_SHA and sha(ROOT/c['paper_file'])==PAPER_SHA
 assert c['spatial_lag_order']==1 and c['include_center'] is False
 assert c['permutations']==CFG['permutations'] and c['permutations']>=1000
 assert c['permutation_stage']==1 and c['tail']=='upper'
 assert c['continuous_binning'] is False
 return c

def get_graph(k):
 g=sparse.load_npz(ROOT/f'data/processed/graph_k{k}.npz').tocsr()
 assert g.diagonal().sum()==0 and (g!=g.T).nnz==0
 assert np.diff(g.indptr).min()>0,'No undefined isolated neighborhoods allowed'
 return g.indptr.astype(np.int64),g.indices.astype(np.int64)

def fingerprint():
 c=config_check()
 obj=dict(data_sha256=sha(ROOT/'data/processed/plots.parquet'),
          node_order_sha256=sha(ROOT/'data/processed/graph_nodes.csv'),
          graph_sha256=sha(ROOT/f'data/processed/graph_k{CFG["graph_primary_k"]}.npz'),
          source_code_sha256=sha(Path(__file__)),swmi=c,
          seed=CFG['seed'],factors=FACTORS,alpha=CFG['alpha'])
 return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest(),obj

def checkpoint_path(factor,start,end,fingerprint):
 return ROOT/f'checkpoints/swmi_perm_{factor}_{start:05d}_{end:05d}_{fingerprint[:12]}.npz'

def independent_scores(ptr,inds,s,y):
 # Deliberately different: explicit neighbor lists, dictionaries and entropy identity.
 from collections import defaultdict
 joint=defaultdict(float);weights=[]
 for u in range(len(s)):
  neigh=inds[ptr[u]:ptr[u+1]]
  if len(neigh)==0:return np.array([np.nan]*5)
  matches=sum(int(s[v]==s[u] and y[v]==y[u]) for v in neigh)
  w=matches/len(neigh);weights.append(w);joint[(int(s[u]),int(y[u]))]+=w
 z=sum(weights)
 if z==0:return np.array([np.nan]*5)
 x=defaultdict(float);target=defaultdict(float)
 for (a,b),weight in joint.items():x[a]+=weight/z;target[b]+=weight/z
 def entropy(values):return -sum(p*np.log2(p) for p in values if p>0)
 hx=entropy(x.values());hy=entropy(target.values());hj=entropy(w/z for w in joint.values())
 mi=hx+hy-hj
 return np.array([mi/hy if hy>0 else np.nan,mi,hy,hx,hj])

def observed():
 c=config_check();d=load_data();yc,y,labels,pairs=encoding(d);names=list(labels);rows=[]
 outdir=ROOT/'results/baselines';outdir.mkdir(exist_ok=True)
 byk={}
 for kval in [CFG['graph_primary_k'],CFG['graph_sensitivity_k']]:
  ptr,inds=get_graph(kval);allweights=[];values=[]
  for f,s in labels.items():
   v=weighted_scores(ptr,inds,s,y,int(s.max())+1,len(yc));values.append(v)
   w=local_weights(ptr,inds,s,y);allweights.append(w)
   r=dict(graph_knn_k=kval,spatial_lag_order=1,include_center=False,factor=f,n=len(d),
          **dict(zip(OUTPUTS,v)),undefined_reason=reason(v),
          graph=f'data/processed/graph_k{kval}.npz',
          interpretation='weighted nominal association; weights depend on both S and Y')
   rows.append(r)
  byk[kval]=np.stack(values)
  np.savez_compressed(outdir/f'swmi_local_weights_k{kval}.npz',
                      values=np.stack(allweights),stratifications=np.array(names),
                      node_order=d.CN.to_numpy(dtype=str))
 pd.DataFrame(rows).to_csv(outdir/'swmi_observed.csv',index=False)
 native_ed=[];native_joint=[];sens=[]
 for kval,values in byk.items():
  for a,b in pairs:
   ia,ib,ic=[names.index(f) for f in [a,b,a+'__'+b]]
   q1,q2,q12=values[ia,0],values[ib,0],values[ic,0]
   native_ed.append(dict(graph_knn_k=kval,factor1=a,factor2=b,Q1=q1,Q2=q2,
                         Q_difference=q1-q2,inference='descriptive_native_Q_comparison_only'))
   native_joint.append(dict(graph_knn_k=kval,factor1=a,factor2=b,Q1=q1,Q2=q2,Q12=q12,
                            increment_over_factor1=q12-q1,increment_over_factor2=q12-q2,
                            nested_partition=(a,b) in [('STATE','UNIT'),('ECO_DIV','ECO_PROV')],
                            inference='native_joint_association; no invented ADGD interaction classification'))
 for i,f in enumerate(names):
  sens.append(dict(factor=f,n=len(d),Q_k5=byk[5][i,0],Q_k8=byk[8][i,0],
                   Q_change=byk[8][i,0]-byk[5][i,0],
                   H_w_Y_k5=byk[5][i,2],H_w_Y_k8=byk[8][i,2],
                   protocol='same sample; spatial lag 1; centers excluded; observed sensitivity only'))
 pd.DataFrame(native_ed).to_csv(outdir/'swmi_native_ed.csv',index=False)
 pd.DataFrame(native_joint).to_csv(outdir/'swmi_native_joint.csv',index=False)
 pd.DataFrame(sens).to_csv(ROOT/'results/robustness/swmi_graph_sensitivity.csv',index=False)
 return d,yc,y,labels,byk[CFG['graph_primary_k']]

def permutations(workers=None):
 c=config_check();d,yc,y,labels,obs=observed();J=c['permutations'];ptr,inds=get_graph(CFG['graph_primary_k'])
 fp,fpinfo=fingerprint();block=int(CFG['checkpoint_batch']);tasks=[(fi,start,min(start+block,J)) for fi in range(4) for start in range(0,J,block)]
 # Compile before starting threads. Each repeat uses the exact original FD label stream.
 weighted_scores(ptr,inds,labels[FACTORS[0]],y,int(labels[FACTORS[0]].max())+1,len(yc))
 def run(task):
  fi,start,end=task;f=FACTORS[fi];path=checkpoint_path(f,start,end,fp)
  if path.exists():
   with np.load(path) as z:
    assert str(z['fingerprint'])==fp,'SWMI checkpoint inputs/code changed'
    assert np.array_equal(z['repeat_ids'],np.arange(start,end))
    x=z['values'].copy()
  else:
   s=labels[f];m=int(s.max())+1;x=np.empty((end-start,len(OUTPUTS)))
   for rep in range(start,end):
    sp=rng(1,fi,rep).permutation(s)
    x[rep-start]=weighted_scores(ptr,inds,sp,y,m,len(yc))
   tmp=str(path)+'.tmp.npz';np.savez_compressed(tmp,values=x,fingerprint=fp,repeat_ids=np.arange(start,end));Path(tmp).replace(path)
  assert x.shape==(end-start,len(OUTPUTS))
  return fi,start,end,x
 arr=np.empty((4,J,len(OUTPUTS)));done=0;starttime=time.time()
 with ThreadPoolExecutor(max_workers=workers or int(os.getenv('FIA_ADGD_WORKERS',CFG['workers']))) as ex:
  for fut in as_completed([ex.submit(run,t) for t in tasks]):
   fi,start,end,x=fut.result();arr[fi,start:end]=x;done+=end-start
   if done%1000==0:print('SWMI permutations',done,'/',4*J,'elapsed_s',round(time.time()-starttime,1),flush=True)
 np.savez_compressed(ROOT/'results/baselines/swmi_permutation_replicates.npz',values=arr,
                     factors=np.array(FACTORS),metrics=np.array(OUTPUTS),repeat_ids=np.arange(J),
                     seed=CFG['seed'],stage=1,fingerprint=fp)
 rows=[]
 for fi,f in enumerate(FACTORS):
  v=obs[fi,0];x=arr[fi,:,0];invalid=int((~np.isfinite(x)).sum())
  # Never silently discard undefined draws or change the number of repetitions.
  assert invalid==0 and np.isfinite(v),f'{f}: undefined statistic, report NA rather than invented p'
  assert x.min()>=-CFG['equality_tolerance'] and x.max()<=1+CFG['equality_tolerance']
  count=int(np.count_nonzero(x>=v));p=(count+1)/(J+1)
  rows.append(dict(factor=f,metric='SWMI',observed=v,k=count,J=J,p=p,significant=p<CFG['alpha'],tail='upper',
                   permutation_mean=float(x.mean()),permutation_sd=float(x.std(ddof=1)),
                   permutation_q05=float(np.quantile(x,.05)),permutation_q50=float(np.quantile(x,.5)),permutation_q95=float(np.quantile(x,.95)),
                   observed_minus_reference=float(v-x.mean()),stream=f'Philox SeedSequence({CFG["seed"]},1,{fi},repeat_id)',
                   null_hypothesis='random stratum labels at fixed Y, nodes and graph; fixed stratum sizes; recompute SWMI weights every draw',
                   interpretation='upper-tail weighted association relative to random stratification',
                   raw_statistic=obs[fi,1],normalization_denominator=obs[fi,2],undefined_permutations=invalid,
                   graph_knn_k=CFG['graph_primary_k'],spatial_lag_order=1,include_center=False))
 result=pd.DataFrame(rows);result.to_csv(ROOT/'results/baselines/swmi_fd.csv',index=False)
 basepath=ROOT/'results/baselines/fd.csv';base=pd.read_csv(basepath);base=base[base.metric!='SWMI']
 pd.concat([base,result],ignore_index=True).to_csv(basepath,index=False)
 defs=json.loads((ROOT/'metadata/baseline_definitions.json').read_text())
 defs['SWMI']=dict(formula='Iw(S;Y)/Hw(Y), both marginals from the same spatially weighted joint table',
                   source=c['paper_file'],source_sha256=PAPER_SHA,spatial_lag_order=1,include_center=False,
                   spatial_weights='fraction of graph neighbors matching BOTH the center S and Y',
                   permutations=J,permutation_object='S labels, same stage-1 streams as prior baselines',
                   recompute_each_permutation=['local spatial weights','weighted joint table','both marginals','Hw(Y)','Iw(S;Y)'],
                   primary_graph_knn=5,sensitivity_graph_knn=8,
                   zero_total_weight='NA; undefined, no invented finite value',zero_weighted_target_entropy='NA; undefined',
                   native_comparisons='joint Q and increments descriptive; no native ED/ID test claimed')
 write_json(ROOT/'metadata/baseline_definitions.json',defs)
 write_json(ROOT/'metadata/swmi_completed.json',dict(status='computed_pending_validation',
            sample_n=len(d),factors=FACTORS,permutations_per_factor=J,actual_repeats=4*J,
            seed=CFG['seed'],stream_stage=1,repeat_ids=[0,J-1],
            checkpoint_batches=len(tasks),fingerprint=fp,fingerprint_inputs=fpinfo,
            undefined_permutations=0,scope='four main FD permutation tests; native Q differences and joint increments; k5/k8 observed sensitivity'))
 return result

def validate():
 J=config_check()['permutations'];d=load_data();yc,y,labels,pairs=encoding(d);ptr,inds=get_graph(5);checks={}
 z=np.load(ROOT/'results/baselines/swmi_permutation_replicates.npz');arr=z['values'];fp,_=fingerprint()
 checks['configured_permutations_per_factor']=arr.shape==(len(FACTORS),J,len(OUTPUTS)) and np.array_equal(z['repeat_ids'],np.arange(J))
 checks['fingerprint_matches']=str(z['fingerprint'])==fp
 if not all(checks.values()):raise AssertionError('SWMI permutation output does not match the current configuration. Run FD and SWMI.')
 checks['finite_permutation_outputs']=bool(np.isfinite(arr).all())
 checks['Q_bounds']=bool(np.all((arr[:,:,0]>=-1e-12)&(arr[:,:,0]<=1+1e-12)))
 checks['no_isolated_nodes']=bool(np.all(arr[:,:,7]==0))
 rows=pd.read_csv(ROOT/'results/baselines/swmi_fd.csv');checks['four_FD_rows']=len(rows)==4 and set(rows.factor)==set(FACTORS)
 replay=[];counts=True
 for fi,f in enumerate(FACTORS):
  s=labels[f];m=int(s.max())+1;v=weighted_scores(ptr,inds,s,y,m,len(yc));row=rows.set_index('factor').loc[f]
  counts &= row.J==J and abs(v[0]-row.observed)<1e-12 and np.count_nonzero(arr[fi,:,0]>=v[0])==row.k and abs(row.p-(row.k+1)/(J+1))<1e-14
  for rep in sorted({i for i in [0,17,73,257,2026,J-1] if i<J}):
   sp=rng(1,fi,rep).permutation(s);got=weighted_scores(ptr,inds,sp,y,m,len(yc))
   replay.append(dict(factor=f,repeat_id=rep,max_abs=float(np.max(abs(got-arr[fi,rep])))))
 checks['tail_counts_and_p']=bool(counts and (rows.p>0).all())
 checks['selected_repeat_replays']=all(r['max_abs']<1e-12 for r in replay)
 # Independent pure-Python dictionary verification of whole observed graphs.
 errors=[]
 for kval in [5,8]:
  p,i=get_graph(kval)
  for f in FACTORS:
   s=labels[f];a=weighted_scores(p,i,s,y,int(s.max())+1,len(yc));b=independent_scores(p,i,s,y)
   errors.append(float(np.max(abs(a[:5]-b))))
 checks['independent_full_graph_formulas']=max(errors)<1e-10
 # Every saved batch must reconstruct the final array and use the same fingerprint.
 batchok=True
 for fi,f in enumerate(FACTORS):
  for start in range(0,J,CFG['checkpoint_batch']):
   end=min(start+CFG['checkpoint_batch'],J)
   with np.load(checkpoint_path(f,start,end,fp)) as b:
    batchok &= str(b['fingerprint'])==fp and np.array_equal(b['values'],arr[fi,start:end])
 checks['all_checkpoint_batches_reconciled']=bool(batchok)
 obs=pd.read_csv(ROOT/'results/baselines/swmi_observed.csv')
 checks['ten_partitions_two_graphs']=len(obs)==20 and obs.undefined_reason.isna().all()
 nested=True
 for kval in [5,8]:
  v=obs[obs.graph_knn_k==kval].set_index('factor')
  for a,b in [('STATE','UNIT'),('ECO_DIV','ECO_PROV')]:nested &= abs(v.loc[b,'Q_SWMI']-v.loc[a+'__'+b,'Q_SWMI'])<1e-12
 checks['nested_partition_identity']=bool(nested)
 previous=json.loads((ROOT/'metadata/pre_swmi_artifact_hashes.json').read_text())
 prior=pd.read_csv(ROOT/'metadata/pre_swmi_fd.csv')
 same_count=prior.J.eq(J).all()
 expected_fd_changes={'results/fd/fd.csv','results/fd/permutation_replicates.npz'}
 unchanged=[]
 for name,digest in previous.items():
  if name=='results/baselines/fd.csv':continue # Additive master table is expected to change.
  if not same_count and name in expected_fd_changes:continue
  if sha(ROOT/name)!=digest:unchanged.append(name)
 checks['prior_numeric_artifacts_unchanged']=not unchanged
 current=pd.read_csv(ROOT/'results/baselines/fd.csv')
 old=current[current.metric!='SWMI'][prior.columns].reset_index(drop=True)
 comparison=prior.columns if same_count else ['factor','metric','observed','raw_statistic','normalization_denominator']
 pd.testing.assert_frame_equal(old[comparison],prior[comparison],check_dtype=False,rtol=1e-13,atol=1e-15)
 checks['prior_baseline_observed_values_preserved']=old.J.eq(J).all()
 checks['master_table_includes_four_SWMI_rows']=len(current)==len(prior)+4 and (current.metric=='SWMI').sum()==4
 tests=json.loads((ROOT/'metadata/swmi_tests.json').read_text())
 checks['hand_graph_and_independent_tests']=tests['passed']
 report=dict(status='complete' if all(checks.values()) else 'failed',checks=checks,
             actual_permutations_per_factor=J,actual_total_permutations=len(FACTORS)*J,
             independent_max_abs=max(errors),replays=replay,changed_prior_artifacts=unchanged,
             SWMI_source_sha256=PAPER_SHA,spatial_lag_order=1,center_excluded=True)
 write_json(ROOT/'metadata/swmi_validation.json',report)
 if not all(checks.values()):raise AssertionError(str(checks))
 completed=json.loads((ROOT/'metadata/swmi_completed.json').read_text());completed['status']='complete';write_json(ROOT/'metadata/swmi_completed.json',completed)
 return checks

def figures():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 x=pd.read_csv(ROOT/'results/baselines/swmi_fd.csv').set_index('factor').loc[FACTORS]
 sens=pd.read_csv(ROOT/'results/robustness/swmi_graph_sensitivity.csv').set_index('factor').loc[FACTORS]
 fig,axes=plt.subplots(1,2,figsize=(12,4));xx=np.arange(4)
 axes[0].scatter(xx,x.observed,label='Observed Q',color='navy')
 axes[0].scatter(xx+.12,x.permutation_mean,label='Permutation mean',color='darkorange',marker='s')
 axes[0].vlines(xx+.12,x.permutation_q05,x.permutation_q95,color='darkorange',label='Random 5%-95% range')
 axes[0].set(title=f'SWMI: {int(x.J.iloc[0]):,} S-label permutations',ylabel='Native weighted Q')
 for kval,color in [(5,'navy'),(8,'darkorange')]:axes[1].plot(xx,sens[f'Q_k{kval}'],'o-',label=f'kNN={kval}, lag=1',color=color)
 axes[1].set(title='Same sample: graph parameter sensitivity',ylabel='Observed native weighted Q')
 for ax in axes:ax.set_xticks(xx,FACTORS);ax.legend(fontsize=8);ax.grid(alpha=.15)
 fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(ROOT/f'figures/swmi_fd_and_sensitivity.{ext}',dpi=180,bbox_inches='tight')
 plt.close(fig)
 fp=ROOT/'metadata/figures_completed.json';meta=json.loads(fp.read_text())
 meta['figure_pairs']=sorted(set(meta['figure_pairs']+['swmi_fd_and_sensitivity']));write_json(fp,meta)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int);parser.add_argument('--validate-only',action='store_true');a=parser.parse_args()
 if not a.validate_only:permutations(a.workers)
 validate();figures();print(f'SWMI COMPLETE: {len(FACTORS)} x {CFG["permutations"]} permutations; formulas, replays and batches verified',flush=True)

if __name__=='__main__':main()
