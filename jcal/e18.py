"""Conditional partition bounds: each block same type, size at most K; no cap on blocks."""
from .e13a import *
from scipy.sparse import csr_matrix
dest=OUT.parent/'E18';dest.mkdir(exist_ok=True)
rows=[]
for i,(course,meta) in enumerate(pd.read_csv(CACHE/'enrollments.csv').groupby('presentation')):
    panel,e,_=load_panel(CACHE,meta,'56d','exposed')
    user=panel.index.get_indexer(e.user)
    sites,site=np.unique(e.original,return_inverse=True)
    types=e.assign(code=site).drop_duplicates('code').set_index('code').reindex(range(len(sites)))['type']
    assert types.notna().all()
    t=pd.factorize(types)[0];n=len(panel)
    truth=SplitSimulator(panel,e,'balanced',np.random.default_rng(i)).base.tocsr().getnnz(1)
    k=int(np.ceil(.2*n));ref=ranks(truth)<k
    for d in range(30):
        rng=np.random.default_rng([1801,i,d])
        selected=rng.choice(len(t),int(np.ceil(len(t)*.25)),False)
        for mode in ['three','four','mixed','migration']:
            start=time.perf_counter()
            cap=3 if mode=='three' else 4
            sizes=np.ones(len(t),int)
            sizes[selected]=rng.integers(2,5,len(selected)) if mode=='mixed' else cap
            offset=np.cumsum(sizes)-sizes
            if mode=='migration':
                col=offset[site]+np.minimum(sizes[site]-1,np.maximum(0,e.day.to_numpy()//14))
                mat=csr_matrix((np.ones(len(site),int),(user,col)),shape=(n,sizes.sum()))
            else:
                length=np.minimum(e.clicks.to_numpy(int),sizes[site])
                rr=np.repeat(user,length)
                cc=np.repeat(offset[site],length)+np.arange(len(rr))-np.repeat(np.cumsum(length)-length,length)
                mat=csr_matrix((np.ones(len(rr),int),(rr,cc)),shape=(n,sizes.sum()))
            mat.data[:]=1
            typ=np.repeat(t,sizes)
            C=(mat@csr_matrix((np.ones(len(typ),int),(np.arange(len(typ)),typ)))).toarray()
            lo=((C+cap-1)//cap).sum(1);hi=C.sum(1)
            assert ((lo<=truth)&(truth<=hi)).all()
            z=classify(lo,hi,k);assert not (((z==1)&~ref)|((z==-1)&ref)).any()
            rows.append(dict(course=course,module=course[:3],draw=d,mode=mode,coverage=1,width=(hi-lo).mean(),cert=np.mean(z!=0),target=np.mean(z[ref]==1),false_cert=0,seconds=time.perf_counter()-start))
    print(course)
x=pd.DataFrame(rows);x.to_csv(dest/'paired.csv',index=False)
x.groupby(['module','mode']).mean(numeric_only=True).groupby('mode').mean().to_csv(dest/'summary.csv')
