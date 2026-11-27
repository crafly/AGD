from common import *
from sklearn.neighbors import BallTree
from scipy import sparse

def build_graph(d,k):
 xy=np.radians(d[['LAT','LON']].to_numpy());tree=BallTree(xy,metric='haversine');dist,idx=tree.query(xy,k=k+2)
 rows=[];cols=[];lengths=[];boundary_ties=0
 for i in range(len(d)):
  keep=idx[i]!=i;ix=idx[i][keep];dd=dist[i][keep];order=np.lexsort((ix,dd));ix=ix[order];dd=dd[order]
  if len(dd)>k and abs(dd[k]-dd[k-1])<=1e-14:
   boundary_ties+=1
   qi,qd=tree.query_radius(xy[i:i+1],r=float(dd[k-1])+1e-14,return_distance=True)
   ix=qi[0];dd=qd[0];keep=ix!=i;ix=ix[keep];dd=dd[keep];order=np.lexsort((ix,dd));ix=ix[order];dd=dd[order]
  assert len(ix)>=k
  rows.extend([i]*k);cols.extend(ix[:k].tolist());lengths.extend((dd[:k]*6371.0088).tolist())
 directed=sparse.csr_matrix((np.ones(len(rows),dtype=np.uint8),(rows,cols)),shape=(len(d),len(d)))
 assert CFG['graph_symmetrization']=='union'
 graph=directed.maximum(directed.T).tocsr();graph.setdiag(0);graph.eliminate_zeros();graph.sort_indices()
 sparse.save_npz(ROOT/f'data/processed/graph_k{k}.npz',graph)
 # Add center once, only for SRS local neighborhoods; spatial graph itself is self-free.
 local=(graph+sparse.eye(len(d),dtype=np.uint8,format='csr')).tocsr();local.sort_indices()
 sparse.save_npz(ROOT/f'data/processed/neighborhoods_k{k}.npz',local)
 np.savez_compressed(ROOT/f'data/processed/directed_knn_k{k}.npz',indices=np.asarray(cols).reshape(-1,k),distance_km=np.asarray(lengths).reshape(-1,k))
 deg=np.diff(graph.indptr);dup=d.groupby(['LAT','LON']).size();dup=dup[dup>1]
 write_json(ROOT/f'metadata/graph_k{k}.json',dict(n=len(d),k=k,algorithm='BallTree haversine on NAD83 public latitude/longitude treated as spherical coordinates',earth_radius_km=6371.0088,distance_units='km',self_excluded_from_knn=True,center_in_srs=True,symmetrization='union',undirected_edges=int(graph.nnz//2),degree_min=int(deg.min()),degree_max=int(deg.max()),degree_mean=float(deg.mean()),degree_quantiles=np.quantile(deg,[0,.05,.5,.95,1]).tolist(),isolated_nodes=int((deg==0).sum()),duplicate_coordinate_groups=len(dup),duplicate_coordinate_nodes=int(dup.sum()),zero_distance_directed_edges=int((np.asarray(lengths)==0).sum()),distance_quantiles_km=np.quantile(lengths,[0,.05,.5,.95,.99,1]).tolist(),knn_boundary_tie_nodes=boundary_ties,tie_break='exact angular distance then ascending node index; nodes sorted by CN',node_order_hash=sha(ROOT/'data/processed/graph_nodes.csv')))
 pd.DataFrame({'node':np.arange(len(d)),'degree':deg}).to_csv(ROOT/f'metadata/graph_degrees_k{k}.csv',index=False)
 print('GRAPH',k,graph.nnz//2,flush=True)

def main():
 d=load_data();assert d.CN.is_monotonic_increasing
 d[['CN','spatial_key','LAT','LON']].reset_index(names='node').to_csv(ROOT/'data/processed/graph_nodes.csv',index=False)
 for k in [CFG['graph_primary_k'],CFG['graph_sensitivity_k']]:build_graph(d,k)
if __name__=='__main__':main()
