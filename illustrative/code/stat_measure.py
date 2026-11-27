import math
from collections import Counter
import numpy as np

def _mode(v):
    c=Counter(v);m=max(c.values())
    return sorted([k for k,n in c.items() if n==m],key=str)[0]
def _entropy(v):
    c=Counter(v);n=len(v)
    return -sum((x/n)*math.log(x/n) for x in c.values() if x)
def _gini(v):
    c=Counter(v);n=len(v)
    return 1-sum((x/n)**2 for x in c.values())
def _iqr(v):
    a=np.asarray(v,float);return float(np.quantile(a,.75)-np.quantile(a,.25))
def _cv(v):
    a=np.asarray(v,float);mu=float(np.mean(a));sd=float(np.std(a,ddof=0))
    return sd/abs(mu) if abs(mu)>1e-12 else float("inf")

def mean(U,eq,y):
    y=np.asarray(y,float);g=float(np.mean(y))
    C=sum(len(i)/U*abs(float(np.mean(y[i]))-g) for i in eq)
    D=max(float(np.max(y))-g,g-float(np.min(y)));return C/D if D>0 else 0.
def median(U,eq,y):
    y=np.asarray(y,float);g=float(np.median(y))
    C=sum(len(i)/U*abs(float(np.median(y[i]))-g) for i in eq)
    D=max(float(np.max(y))-g,g-float(np.min(y)));return C/D if D>0 else 0.
def qstatistics(U,eq,y):
    y=np.asarray(y,float);v=float(np.var(y,ddof=0))
    if v<=1e-15:return 0.
    return 1-sum(len(i)*float(np.var(y[i],ddof=0)) for i in eq)/(U*v)
def cv(U,eq,y):
    y=np.asarray(y,float);g=_cv(y)
    C=sum(len(i)/U*abs(_cv(y[i])-g) for i in eq)
    return 2/math.pi*math.atan(C)
def iqr(U,eq,y):
    y=np.asarray(y,float);g=_iqr(y)
    C=sum(len(i)/U*abs(_iqr(y[i])-g) for i in eq)
    D=float(np.max(y)-np.min(y));return C/D if D>0 else 0.


def relative_entropy_continuous(U, eq, y):
    """Bai et al. (2023) R_C, using the shared histogram from the NRSA case."""
    y = np.asarray(y, dtype=float)
    pooled_counts, edges = np.histogram(y, bins="fd")
    pooled_probability = pooled_counts / U
    score = 0.0
    for indices in eq:
        counts, _ = np.histogram(y[indices], bins=edges)
        occupied = counts > 0
        probability = counts[occupied] / len(indices)
        divergence = np.sum(probability * np.log(probability / pooled_probability[occupied]))
        score += (len(indices) / U) * math.atan(max(0.0, divergence))
    return (2.0 / math.pi) * score


def _decision(U,deceq):
    if len(deceq)==U and (not deceq or not isinstance(deceq[0],(list,tuple,np.ndarray))):
        return np.asarray(deceq,object)
    y=np.empty(U,object)
    for j,idx in enumerate(deceq):
        for i in idx:y[i]=j
    return y
def mode(U,eq,deceq):
    y=_decision(U,deceq);g=_mode(list(y))
    return sum(len(i)/U*int(_mode(list(y[i]))!=g) for i in eq)
def shannon(U,eq,deceq):
    y=_decision(U,deceq);H0=_entropy(list(y))
    if H0<=1e-15:return 0.
    return 1-sum(len(i)/U*_entropy(list(y[i])) for i in eq)/H0
def _ce(U,eq,y):
    cats=sorted(set(y),key=str);total=0.
    for i in eq:
        c=Counter(y[i]);ni=len(i)
        for cat in cats:
            nij=c.get(cat,0);total+=nij*(ni-nij)/(U**2)
    return total
def ce(U,eq,deceq):
    y=_decision(U,deceq);CEg=_ce(U,[list(range(U))],y)
    if CEg<=1e-15:return 0.
    # Manuscript Eq. (15): normalize by the complementary entropy of
    # the unstratified target, not by a stratification-dependent baseline.
    return 1-_ce(U,eq,y)/CEg
def gini(U,eq,deceq):
    y=_decision(U,deceq);G0=_gini(list(y))
    if G0<=1e-15:return 0.
    return 1-sum(len(i)/U*_gini(list(y[i])) for i in eq)/G0

MEASURES={"mean":mean,"median":median,"qstatistics":qstatistics,"cv":cv,"iqr":iqr,
          "mode":mode,"shannon":shannon,"ce":ce,"gini":gini}
