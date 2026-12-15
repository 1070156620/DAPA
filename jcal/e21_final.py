from .e13a import *
from .e11 import evaluate
from itertools import product
from pathlib import Path
import hashlib,sys,importlib.metadata
root=OUT.parent
dest=root/'E21_final'
family=[('target','JointBudgeted','Marginal'),('auc','DAPA-Active','Boundary-aware'),('auc','DAPA-Active','Link-uncertainty'),('auc','DAPA-Active','Co-visit')]
def check(ok,msg):
    if not ok:raise ValueError(msg)
def fresh():
    rows=[]
    for i,(course,meta) in enumerate(pd.read_csv(CACHE/'enrollments.csv').groupby('presentation')):
        path=dest/f'{course}.csv'
        if path.exists():
            saved=pd.read_csv(path)
            expected={int(np.random.SeedSequence([21102,i,d]).generate_state(1)[0]) for d in range(2)}
            methods={'Marginal','Pairwise','JointBudgeted','DAPA-Active','Boundary-aware','Link-uncertainty','Co-visit'}
            check(len(saved)==14 and saved.course.eq(course).all() and saved.module.eq(course[:3]).all() and set(zip(saved.seed,saved.method))==set(product(expected,methods)),f'invalid checkpoint {path}')
            rows.extend(saved.to_dict('records'))
            print(i+1,course,'resumed',flush=True)
            continue
        params=json.loads((root/'E12b_30'/f'{course[:3]}.json').read_text())
        panel,e,_=load_panel(CACHE,meta,'56d','exposed')
        sim=SplitSimulator(panel,e,'balanced',np.random.default_rng([21101,i]))
        ref=ranks(sim.base.tocsr().getnnz(axis=1))<int(np.ceil(.2*len(panel)))
        for d in range(2):
            seed=int(np.random.SeedSequence([21102,i,d]).generate_state(1)[0])
            obs,key=project(sim,seed)
            a,b,j,cell=features(obs)
            V=obs.visits.T.toarray().astype(bool);deg=V.sum(1)
            base=a,b,np.array(params['prob'])[cell],V,deg,deg[a]+deg[b],(obs.visits.T@obs.visits).toarray()[a,b],Recovery(obs).type_code
            bounds=Recovery(obs).bounds(key[:int(len(key)*.5+.5)],len(V)//2)
            z,status=evaluate(obs,bounds,ref)
            for method in ['Marginal','Pairwise','JointBudgeted']:
                v=z[method].to_numpy();check(not (((v==1)&~ref)|((v==-1)&ref)).any(),'false certificate')
                rows.append(dict(course=course,module=course[:3],seed=seed,method=method,target=np.mean(v[ref]==1),cert=np.mean(v!=0)))
            for method in ['DAPA-Active','Boundary-aware','Link-uncertainty','Co-visit']:
                g=pd.DataFrame(trial(obs,key,ref,.5,params,seed,method,base))
                rows.append(dict(course=course,module=course[:3],seed=seed,method=method,target=g.inside.iloc[-1]/ref.sum(),cert=g.cert.iloc[-1]/len(ref),auc=np.trapezoid(np.pad(g.cert.to_numpy()/len(ref),(0,201-len(g)),mode="edge"))/200))
        pd.DataFrame(rows[-14:]).to_csv(path.with_suffix('.tmp'),index=False)
        path.with_suffix('.tmp').replace(path)
        print(i+1,course,flush=True)
    return pd.DataFrame(rows)
def stats(x,tag,reps):
    check(x.course.nunique()==22 and x.module.nunique()==7,tag)
    signs=np.array(list(product([-1,1],repeat=7)))
    results=[];details=[]
    for metric,a,b in family:
        y=x[x.method.isin([a,b])].pivot(index=['module','course','seed'],columns='method',values=metric)
        check(len(y)==22*reps and y.notna().all().all() and y.groupby(level='course').size().eq(reps).all(),tag+' incomplete')
        m=y.groupby(level=['module','course']).mean().groupby(level='module').mean()
        v=(m[a]-m[b]).to_numpy()
        boot=np.random.default_rng(21003).choice(v,(10000,7)).mean(1)
        lo,hi=np.quantile(boot,[.025,.975])
        results.append(dict(source=tag,metric=metric,first=a,second=b,delta=v.mean(),lower=lo,upper=hi,
            positive=int((v>0).sum()),p=np.mean(abs((signs*v).mean(1))>=abs(v.mean())-1e-12)))
        for mod,val in zip(m.index,v):details.append(dict(source=tag,module=mod,metric=metric,first=a,second=b,delta=val))
    t=pd.DataFrame(results).sort_values('p')
    t['holm']=np.minimum(1,np.maximum.accumulate(t.p.to_numpy()*np.arange(4,0,-1)))
    return t,pd.DataFrame(details)
def main():
    dest.mkdir(exist_ok=True)
    files=[root/'E11_30/metrics.csv',root/'E13a_30_22/budget_curves.csv',root/'E21/replication.csv']
    e=pd.read_csv(files[0]).query("mechanism=='balanced' and disclosure==0.5").rename(columns={'in_rate':'target'})
    a=pd.read_csv(files[1]).query("level==0.5 and budget==200").rename(columns={'auc_normalized':'auc'})
    keys=['module','course','draw']
    a=a.merge(e[keys+['seed']].drop_duplicates(),on=keys,how='left',validate='m:1')
    mainset=pd.concat([e,a],ignore_index=True)
    old=pd.read_csv(files[2])
    print('Checking original and prior results',flush=True)
    primary=stats(mainset,'primary',30)
    prior=stats(old,'previous',2)
    new=fresh()
    sets=[set(d.seed) for d in (mainset,old,new)]
    check(len(sets[2])==44 and not sets[2]&(sets[0]|sets[1]) and not sets[0]&sets[1],'seed overlap')
    tables,details=zip(primary,prior,stats(new,'fresh',2))
    result=pd.concat(tables)
    result.to_csv(dest/'comparisons.csv',index=False)
    pd.concat(details).to_csv(dest/'module_deltas.csv',index=False)
    new.to_csv(dest/'replication.csv',index=False)
    files+=list(Path('jcal').glob('*.py'))+list(Path('dapa').glob('*.py'))+list((root/'E12b_30').glob('*.json'))+list(CACHE.glob('*'))+list((root/'E25_complete').glob('*'))
    def digest(f):
        with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
    manifest=dict(python=sys.version,versions={k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy','networkx','pyarrow']},family=family,seeds=[21101,21102],sha256={str(f):digest(f) for f in files if f.is_file()})
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print(result.to_string(index=False))
    print('E21 statistics complete',dest)
if __name__=='__main__':main()
