"""Freeze official raw files; atomic downloads, CRCs, hashes, resumable manifest."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import urllib.request,hashlib,zipfile,json,csv,time,threading,sys
ROOT=Path(__file__).resolve().parents[1]
STATES='AL AZ AR CA CO CT DE FL GA ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY'.split()
BASE='https://apps.fs.usda.gov/fia/datamart/CSV/'
LOCK=threading.Lock()
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def save(records):
 p=ROOT/'metadata/download_manifest.json'; tmp=p.with_suffix('.tmp')
 tmp.write_text(json.dumps(records,indent=2));tmp.replace(p)
 with open(ROOT/'metadata/download_manifest.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=['file','url','status','retrieved_utc','bytes','sha256','http','zip_members','crc_ok','error']);w.writeheader();w.writerows(records[k] for k in sorted(records))
def fetch(name,url,records):
 p=ROOT/'data/raw'/name
 prior=records.get(name)
 if p.exists() and prior and prior.get('status')=='complete':
  if sha(p)!=prior['sha256']: raise RuntimeError('Frozen file hash mismatch: '+name)
  print('REUSE',name,flush=True);return
 for attempt in range(4):
  try:
   req=urllib.request.Request(url,headers={'User-Agent':'FIA-ADGD reproducible research/1.0'})
   with urllib.request.urlopen(req,timeout=120) as r,open(str(p)+'.part','wb') as out:
    headers=dict(r.headers)
    while True:
     buf=r.read(1<<20)
     if not buf:break
     out.write(buf)
   tmp=Path(str(p)+'.part');members=[];crc=None
   if name.endswith('.zip'):
    with zipfile.ZipFile(tmp) as z:
     members=z.namelist();bad=z.testzip()
     if bad:raise ValueError('ZIP CRC failed '+bad)
     crc=True
   if name.endswith('.csv') and b'VALUE,' not in tmp.read_bytes()[:200]:raise ValueError('Not a reference CSV')
   if name.endswith('.pdf') and not tmp.read_bytes()[:5]==b'%PDF-':raise ValueError('Not PDF')
   row=dict(file=name,url=url,status='complete',retrieved_utc=datetime.now(timezone.utc).isoformat(),bytes=tmp.stat().st_size,sha256=sha(tmp),http=headers,zip_members=members,crc_ok=crc,error='')
   tmp.replace(p)
   with LOCK:records[name]=row;save(records)
   print('COMPLETE',name,row['bytes'],flush=True);return
  except Exception as e:
   print('RETRY',name,attempt+1,str(e),flush=True)
   if attempt<3:time.sleep(2**attempt)
   else:
    with LOCK:records[name]=dict(file=name,url=url,status='failed',retrieved_utc=datetime.now(timezone.utc).isoformat(),bytes=0,sha256='',http={},zip_members=[],crc_ok=False,error=str(e));save(records)
def main():
 p=ROOT/'metadata/download_manifest.json';records=json.loads(p.read_text()) if p.exists() else {}
 tasks=[(f'{s}_{t}.zip',BASE+f'{s}_{t}.zip') for s in STATES for t in ['PLOT','PLOTGEOM','COND']]
 tasks += [(t+'.csv',BASE+t+'.csv') for t in ['REF_FOREST_TYPE','REF_FOREST_TYPE_GROUP']]
 tasks += [('fiadb_user_guide_v91.pdf','https://research.fs.usda.gov/sites/default/files/2023-11/wo-fiadb_user_guide_p2_9-1_final.pdf'),('fiadb_user_guide_v94.pdf','https://research.fs.usda.gov/sites/default/files/2025-08/wo-v9-4_Aug2025_UG_FIADB_database_description_NFI.pdf'),('usfs_ecoregions_2007.pdf','https://www.fs.usda.gov/research/publications/misc/73327-wo-gtr-76b-mcnab2007.pdf'),('usfs_ecoregion_dictionary.pdf','https://www.fs.usda.gov/nrm/documents/fsveg/data_dictionary/dd_application_tables.pdf')]
 with ThreadPoolExecutor(max_workers=8) as ex:
  for f in as_completed([ex.submit(fetch,*t,records) for t in tasks]):f.result()
 failed=[n for n,_ in tasks if records.get(n,{}).get('status')!='complete']
 print('FAILED:',failed,flush=True)
 if failed:sys.exit(1)
if __name__=='__main__':main()
