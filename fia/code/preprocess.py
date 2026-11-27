"""Audited latest eligible plot selection followed by forest/primary-condition filtering."""
from common import *
from download import STATES
import zipfile,re,itertools
PLOT=['CN','STATECD','UNITCD','COUNTYCD','PLOT','MEASYEAR','MEASMON','MEASDAY','PLOT_STATUS_CD','QA_STATUS','SUBCYCLE','LAT','LON','INVYR','PREV_PLT_CN']
GEOM=['CN','ECOSUBCD','LAT','LON'];COND=['PLT_CN','CONDID','COND_STATUS_CD','FORTYPCD','CONDPROP_UNADJ']
KEY=['STATECD','UNITCD','COUNTYCD','PLOT']
def read(state,t,cols):
 with zipfile.ZipFile(ROOT/f'data/raw/{state}_{t}.zip') as z:
  names=[x for x in z.namelist() if x.lower().endswith('.csv')];assert len(names)==1
  with z.open(names[0]) as f:
   head=pd.read_csv(f,nrows=0).columns.tolist()
  absent=set(cols)-set(head)
  if absent:raise ValueError(f'{state}_{t}: missing fields {absent}')
  with z.open(names[0]) as f:d=pd.read_csv(f,usecols=cols,dtype=str)
 return d,head

def num(d,cols):
 for c in cols:d[c]=pd.to_numeric(d[c],errors='coerce')
 return d

def latest(d,missing_last=False):
 d=d.copy();d['_month_sort']=d.MEASMON.fillna(13 if missing_last else -1);d['_day_sort']=d.MEASDAY.fillna(32 if missing_last else -1)
 return d.sort_values(['MEASYEAR','_month_sort','_day_sort','CN'],ascending=[True,True,True,False]).drop_duplicates('spatial_key',keep='last').drop(columns=['_month_sort','_day_sort'])

def primary(c):
 v=c[(c.COND_STATUS_CD==1)&np.isfinite(c.CONDPROP_UNADJ)&(c.CONDPROP_UNADJ>0)&(c.CONDPROP_UNADJ<=1)&c.CONDID.notna()].copy()
 v=v.sort_values(['PLT_CN','CONDPROP_UNADJ','CONDID'],ascending=[True,False,True])
 return v.drop_duplicates('PLT_CN'),v

def main():
 assert sha(ROOT/'input/current_adgd.pdf')==CFG['paper_sha256']
 ref=pd.read_csv(ROOT/'data/raw/REF_FOREST_TYPE.csv');groups=pd.read_csv(ROOT/'data/raw/REF_FOREST_TYPE_GROUP.csv')
 assert not ref.VALUE.duplicated().any() and not groups.VALUE.duplicated().any()
 typemap=ref.set_index('VALUE').TYPGRPCD.to_dict();groupmap=groups.set_index('VALUE').MEANING.to_dict()
 # Code grammar confirmed against USFS ecological dictionary; 2007 province inventory validates observed parents.
 txt=(ROOT/'metadata/usfs_ecoregions_2007.txt').read_text()
 provinces=set(re.findall(r'(?m)^\s*(M?\d{3})[-–]',txt))
 if not provinces:raise ValueError('Official province list unavailable')
 write_json(ROOT/'metadata/official_province_inventory.json',sorted(provinces))
 flow=[];audit=[];schemas={};kept=[];dateaudit=[];tieaudit=[];chainaudit=[];exclusions=[]
 for state in STATES:
  p,schemas[state+'_PLOT']=read(state,'PLOT',PLOT)
  assert not p.CN.duplicated().any(),state+' PLOT.CN not unique'
  num(p,[c for c in PLOT if c not in ['CN','PREV_PLT_CN']])
  nraw=len(p);p['STATE']=p.STATECD.map(lambda x:str(int(x)) if pd.notna(x) else None)
  p['UNIT']=p.apply(lambda r:f'{int(r.STATECD)}:{int(r.UNITCD)}' if pd.notna(r.STATECD) and pd.notna(r.UNITCD) else None,axis=1)
  p['spatial_key']=p[KEY].apply(lambda r:':'.join(str(int(v)) if pd.notna(v) else 'NA' for v in r),axis=1)
  parent={k:k for k in p.spatial_key.unique()}
  def find(k):
   while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
   return k
  lookup=p.set_index('CN')['spatial_key'].to_dict();changed=0;linked=0;unresolved=0
  for cn,prev,key,qa,sub in p[['CN','PREV_PLT_CN','spatial_key','QA_STATUS','SUBCYCLE']].itertuples(index=False,name=None):
   if pd.isna(prev):continue
   if prev not in lookup:unresolved+=1;continue
   if qa!=1 or sub==99:continue
   linked+=1;old=lookup[prev]
   if old!=key:
    changed+=1;chainaudit.append(dict(state=state,CN=cn,PREV_PLT_CN=prev,current_key=key,previous_key=old))
    x,z=find(old),find(key)
    if x!=z:parent[max(x,z)]=min(x,z)
  p['spatial_key']=p.spatial_key.map(find)
  lo,hi=CFG['measurement_years'];v=p[p.MEASYEAR.between(lo,hi)].copy();nwindow=len(v)
  qa_missing=int(v.QA_STATUS.isna().sum());sub_missing=int(v.SUBCYCLE.isna().sum())
  v=v[(v.QA_STATUS==1)&v.SUBCYCLE.notna()&(v.SUBCYCLE!=99)].copy();nqa=len(v)
  # Spatial identifiers must be complete. Missing key fields are never allowed to collapse separate plots.
  v=v[v[KEY].notna().all(axis=1)].copy();nkey=len(v)
  uncertain=v[v.MEASMON.isna()|v.MEASDAY.isna()].copy()
  uncertain['state']=state;dateaudit.append(uncertain)
  duplicates=v.groupby(['spatial_key','MEASYEAR','MEASMON','MEASDAY'],dropna=False).size();date_ties=int((duplicates>1).sum())
  q=latest(v);q_alt=latest(v,True);nlatest=len(q)
  date_alt=dict(zip(q_alt.spatial_key,q_alt.CN));q['date_order_alternative_CN']=q.spatial_key.map(date_alt)
  q=q[q.PLOT_STATUS_CD==1].copy();nforest=len(q)
  c,schemas[state+'_COND']=read(state,'COND',COND);ncond=len(c)
  assert not c[['PLT_CN','CONDID']].duplicated().any(),state+' duplicate plot-condition keys'
  orphan=int((~c.PLT_CN.isin(p.CN)).sum())
  c=c[c.PLT_CN.isin(q.CN)].copy();num(c,['CONDID','COND_STATUS_CD','FORTYPCD','CONDPROP_UNADJ'])
  chosen,valid=primary(c)
  maxima=valid.groupby('PLT_CN').CONDPROP_UNADJ.transform('max');ties=valid[valid.CONDPROP_UNADJ==maxima].copy()
  ties['Y_FTG']=ties.FORTYPCD.map(typemap);counts=ties.groupby('PLT_CN').size();ties=ties[ties.PLT_CN.isin(counts[counts>1].index)]
  ties['state']=state;tieaudit.append(ties)
  summary=ties.groupby('PLT_CN').agg(condition_tie_count=('CONDID','size'),condition_tie_different_group=('Y_FTG',lambda x:x.nunique(dropna=False)>1))
  alternative=ties.sort_values('CONDID').drop_duplicates('PLT_CN',keep='last').set_index('PLT_CN').FORTYPCD.map(typemap)
  q=q.merge(chosen,left_on='CN',right_on='PLT_CN',how='left',validate='one_to_one');q=q.merge(summary,left_on='CN',right_index=True,how='left',validate='one_to_one')
  q['condition_tie_count']=q.condition_tie_count.fillna(1).astype(int);q['condition_tie_different_group']=q.condition_tie_different_group.fillna(False).astype(bool)
  q['Y_FTG']=q.FORTYPCD.map(typemap);q['Y_NAME']=q.Y_FTG.map(groupmap);q['alternative_tie_Y_FTG']=q.CN.map(alternative).fillna(q.Y_FTG)
  noarea=q.CONDPROP_UNADJ.isna();nolabel=~noarea & q.Y_NAME.isna()
  for mask,reason in [(noarea,'no_valid_positive_forest_condition_area'),(nolabel,'dominant_condition_label_unmapped')]:
   e=q.loc[mask,['CN','spatial_key']].copy();e['state']=state;e['reason']=reason;exclusions.append(e)
  q=q[~noarea&~nolabel].copy();nlabel=len(q)
  g,schemas[state+'_PLOTGEOM']=read(state,'PLOTGEOM',GEOM);assert not g.CN.duplicated().any()
  num(g,['LAT','LON']);g=g.rename(columns={'LAT':'GEOM_LAT','LON':'GEOM_LON'})
  q=q.merge(g,on='CN',how='left',validate='one_to_one');q['ECOSUBCD']=q.ECOSUBCD.str.replace(r'\s+','',regex=True)
  parsed=q.ECOSUBCD.str.extract(r'^(M?)(\d{3})([A-Za-z]{1,2})$');q['ECO_PROV']=parsed[0]+parsed[1];q['ECO_DIV']=parsed[0]+parsed[1].str[:2]+'0'
  missingeco=q.ECO_PROV.isna();unknown=set(q.ECO_PROV.dropna())-provinces
  if unknown:raise ValueError(f'{state} unexpected ecological provinces: {unknown}; must verify official version')
  badcoords=~(q.LAT.between(-90,90)&q.LON.between(-180,180)&np.isfinite(q.LAT)&np.isfinite(q.LON))
  missingfactor=q[FACTORS].isna().any(axis=1)
  e=q.loc[missingfactor|badcoords,['CN','spatial_key']].copy();e['state']=state;e['reason']=np.where(missingfactor[missingfactor|badcoords],'missing_or_invalid_factor','invalid_public_coordinate');exclusions.append(e)
  coorddiff=int(((q.LAT-q.GEOM_LAT).abs()>1e-9).sum()+((q.LON-q.GEOM_LON).abs()>1e-9).sum())
  q=q[~missingfactor&~badcoords].copy();q['STATE_ABBR']=state;q['Y_FTG']=q.Y_FTG.astype(int);kept.append(q)
  for stage,n in [('all_plot_records',nraw),('measured_2020_2024',nwindow),('standard_QA1_subcycle_not99_known',nqa),('complete_spatial_key',nkey),('latest_eligible_record',nlatest),('latest_accessible_forest',nforest),('dominant_condition_valid_label',nlabel),('common_complete_sample',len(q))]:flow.append(dict(state=state,stage=stage,n=n))
  audit.append(dict(state=state,plot_keys_unique=True,geom_keys_unique=True,cond_keys_unique=True,cond_rows=ncond,orphan_cond_rows=orphan,previous_links=linked,previous_changed_keys=changed,previous_links_unresolved=unresolved,qa_missing_window=qa_missing,subcycle_missing_window=sub_missing,date_missing_eligible=len(uncertain),same_date_tie_groups=date_ties,geom_coordinate_mismatch_fields=coorddiff,no_valid_area=int(noarea.sum()),dominant_label_unmapped=int(nolabel.sum()),missing_ecology=int(missingeco.sum()),invalid_coords=int(badcoords.sum()),sample_n=len(q)))
  print('PREPROCESS',state,len(q),flush=True)
 d=pd.concat(kept,ignore_index=True).sort_values('CN').reset_index(drop=True)
 assert not d.CN.duplicated().any() and not d.spatial_key.duplicated().any()
 for small,big in [('UNIT','STATE'),('ECO_PROV','ECO_DIV')]:assert d.groupby(small)[big].nunique().max()==1
 out=ROOT/'data/processed';d.to_parquet(out/'plots.parquet',index=False);d.to_csv(out/'plots.csv.gz',index=False)
 pd.DataFrame(flow).to_csv(ROOT/'metadata/sample_flow_by_state.csv',index=False)
 pd.DataFrame(flow).groupby('stage',sort=False).n.sum().to_csv(ROOT/'metadata/sample_flow_total.csv')
 pd.DataFrame(audit).to_csv(ROOT/'metadata/state_audit.csv',index=False)
 pd.DataFrame(chainaudit,columns=['state','CN','PREV_PLT_CN','current_key','previous_key']).to_csv(ROOT/'metadata/changed_key_chains.csv',index=False)
 pd.concat(dateaudit).to_csv(ROOT/'metadata/missing_date_records.csv',index=False)
 pd.concat(tieaudit).to_csv(ROOT/'metadata/condition_area_ties.csv',index=False)
 pd.concat(exclusions).to_csv(ROOT/'metadata/exclusions.csv',index=False)
 write_json(ROOT/'metadata/field_schemas.json',schemas)
 categories=groups[['VALUE','MEANING']].copy();categories['n']=categories.VALUE.map(d.Y_FTG.value_counts()).fillna(0).astype(int);categories['observed']=categories.n>0;categories['proportion']=categories.n/len(d);categories.to_csv(ROOT/'metadata/target_categories.csv',index=False)
 d.groupby(['STATE_ABBR','MEASYEAR']).size().rename('n').to_csv(ROOT/'metadata/state_year_coverage.csv')
 d.groupby('MEASYEAR').size().rename('n').to_csv(ROOT/'metadata/year_coverage.csv')
 d.groupby(['ECOSUBCD','ECO_DIV','ECO_PROV']).size().rename('n').reset_index().to_csv(ROOT/'metadata/ecology_parent_mapping.csv',index=False)
 yc,y,labels,pairs=encoding(d);layer=[];modes=[]
 from statistics import table,details
 for f,s in labels.items():
  labs=d[f].to_numpy() if f in FACTORS else (d[f.split('__')[0]].astype(str)+' × '+d[f.split('__')[1]].astype(str)).to_numpy()
  row=pd.DataFrame({'layer':labs,'Y_FTG':d.Y_FTG})
  comp=row.groupby(['layer','Y_FTG']).size().rename('n').reset_index();comp.to_csv(ROOT/f'metadata/composition_{f}.csv',index=False)
  sizes=row.groupby('layer').size();sizes.rename('n').to_csv(ROOT/f'metadata/layers_{f}.csv')
  for label,n in sizes.items():layer.append(dict(factor=f,layer=label,n=int(n),below_30=bool(n<30)))
  a=table(s,y,len(yc));det=details(a)
  uniq=pd.factorize(pd.MultiIndex.from_frame(d[f.split('__')]),sort=True)[1] if '__' in f else pd.factorize(d[f],sort=True)[1]
  for i in range(len(a)):
   inds=np.flatnonzero(a[i]==a[i].max());modes.append(dict(factor=f,layer=str(uniq[i]),n=int(a[i].sum()),mode=int(yc[inds[0]]),mode_tie_codes='|'.join(map(str,yc[inds])),tie=len(inds)>1))
 pd.DataFrame(layer).to_csv(ROOT/'metadata/all_layer_sizes.csv',index=False);pd.DataFrame(modes).to_csv(ROOT/'metadata/stratum_modes.csv',index=False)
 write_json(ROOT/'metadata/preprocess_summary.json',dict(n=len(d),observed_categories=len(yc),states=d.STATE_ABBR.nunique(),nested_checks=True,coordinate_datum='NAD83',date_sort='year/month/day descending; missing month/day rank before known; exact date ties smallest CN lexicographically; missing fields preserved',missing_date_selected=int((d.MEASMON.isna()|d.MEASDAY.isna()).sum()),date_alternative_changed=int((d.CN!=d.date_order_alternative_CN).sum()),area_tie_selected=int((d.condition_tie_count>1).sum()),area_tie_different_group=int(d.condition_tie_different_group.sum()),previous_chain_changed_key_rows=len(chainaudit)))
if __name__=='__main__':main()
