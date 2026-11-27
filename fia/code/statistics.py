"""Current AD-GD PDF only: equations 2,6–9,11,14–17; no pseudocounts."""
import numpy as np
from numba import njit
@njit(cache=True,nogil=True)
def scores(a):
 m,k=a.shape;n=float(a.sum());tot=a.sum(axis=0)
 out=np.zeros(6);gm=0;gmax=-1.;h=0.;g=1.;hs=0.
 for j in range(k):
  if tot[j]>gmax:gm=j;gmax=tot[j]
  if tot[j]>0:
   p=tot[j]/n;h-=p*np.log2(p);g-=p*p
 cm=0.;ch=0.;ce=0.;cg=0.;mi=0.
 if h==0:out[4]=np.nan
 for i in range(m):
  ni=float(a[i].sum())
  if ni==0:continue
  w=ni/n;hs-=w*np.log2(w);im=0;imax=-1.;hi=0.;gi=1.
  for j in range(k):
   c=float(a[i,j])
   if c>imax:im=j;imax=c
   if c>0:
    p=c/ni;hi-=p*np.log2(p);gi-=p*p
    mi+=c/n*np.log2((c*n)/(ni*tot[j]))
  if im!=gm:cm+=w
  ch+=w*hi;ce+=w*w*gi;cg+=w*gi
 out[0]=cm
 if h>0:out[1]=1-ch/h;out[4]=mi/h
 if g>0:out[2]=1-ce/g;out[3]=1-cg/g
 out[5]=out[4]/hs if hs>0 else np.nan
 return out

def details(a):
 a=np.asarray(a,dtype=np.int64);a=a[a.sum(axis=1)>0];n=a.sum();ni=a.sum(1);w=ni/n;p=a/ni[:,None];pg=a.sum(0)/n
 def ent(q):return -np.sum(q[q>0]*np.log2(q[q>0]))
 h=ent(pg);g=1-np.dot(pg,pg);gi=1-np.sum(p*p,axis=1)
 ch=sum(wi*ent(pi) for wi,pi in zip(w,p));ce=(a*(ni[:,None]-a)).sum()/float(n)**2;cg=np.dot(w,gi)
 cm=np.sum(w[a.argmax(1)!=a.sum(0).argmax()]);sc=scores(a)
 if np.any(sc[:4]<-1e-12) or np.any(sc[:4]>1+1e-12):raise ArithmeticError('ADGD out of bounds')
 return dict(n=int(n),C_Mode=float(cm),C_Shannon=float(ch),C_CE=float(ce),C_Gini=float(cg),H_Y=float(h),G_Y=float(g),H_S=float(ent(w)),CE_pairs=int((a*(ni[:,None]-a)).sum()),CE_n_squared=int(n)**2,global_mode_index=int(a.sum(0).argmax()),global_mode_ties=int(np.sum(a.sum(0)==a.sum(0).max())),stratum_mode_ties=int(np.sum(np.sum(a==a.max(1)[:,None],axis=1)>1)),scores=sc.tolist())
def table(s,y,k,weights=None):
 return np.bincount(s*k+y,weights=weights,minlength=(s.max()+1)*k).reshape(-1,k).astype(np.int64)
@njit(cache=True,nogil=True)
def srs_local(indptr,indices,s,y):
 n=len(s);local=np.empty(n)
 for i in range(n):
  lo=indptr[i];hi=indptr[i+1];pos=0
  for j in range(lo,hi):
   u=indices[j];ok=True
   for t in range(lo,hi):
    v=indices[t]
    if s[u]==s[v] and y[u]!=y[v]:ok=False;break
   if ok:pos+=1
  local[i]=pos/(hi-lo)
 return local
@njit(cache=True,nogil=True)
def srs_native(local):
 z=local.sum();d=z/len(local)
 if z==0:return np.array([d,np.nan])
 # H(q) = log2(z) - sum(gamma log2 gamma)/z; no renormalizing to [0,1].
 h=np.log2(z)
 for v in local:
  if v>0:h-=v*np.log2(v)/z
 return np.array([d,h])
def interaction(s1,s2,s12,tol):
 mn=min(s1,s2);mx=max(s1,s2);sm=s1+s2;flags=[]
 for key,val in [('MIN',mn),('MAX',mx),('SUM',sm)]:
  if abs(s12-val)<=tol:flags.append(key)
 types=[]
 if 'MIN' in flags or 'MAX' in flags:types.append('SFE')
 if 'SUM' in flags:types.append('IND')
 if not flags:
  if s12<mn:types=['NW']
  elif s12<mx:types=['UW']
  elif s12<sm:types=['BE']
  else:types=['NE']
 return '|'.join(types),'|'.join(flags)
