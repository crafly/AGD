import numpy as np

CONTINUOUS_MEASURES={"mean","median","qstatistics","cv","iqr"}
NOMINAL_MEASURES={"mode","shannon","ce","gini"}

def is_continuous(measure):
    if measure in CONTINUOUS_MEASURES:return True
    if measure in NOMINAL_MEASURES:return False
    raise ValueError(f"Unknown measure: {measure}")

def search_eqclass(matrix):
    a=np.asarray(matrix)
    if a.ndim==1:a=a.reshape(-1,1)
    groups={}; order=[]
    for i,row in enumerate(a):
        key=tuple(row.tolist())
        if key not in groups:groups[key]=[];order.append(key)
        groups[key].append(i)
    eq=[groups[k] for k in order]
    labels=np.empty(len(a),dtype=int)
    for j,idx in enumerate(eq):labels[idx]=j
    return eq,labels

def joint_labels(*factors):
    rows=list(zip(*[np.asarray(x).tolist() for x in factors]))
    mp={};out=np.empty(len(rows),dtype=int);nxt=0
    for i,r in enumerate(rows):
        if r not in mp:mp[r]=nxt;nxt+=1
        out[i]=mp[r]
    return out
