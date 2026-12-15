"""E14 supplement. Run from project root via python -m jcal.e14_complete."""
from .e14_policy import trial,classify,budgets
from .e13b import evaluate,validate
from .e12b import OUT,CACHE,load_panel,SplitSimulator,project,features,Recovery,ranks
from dapa.provenance import certify
import numpy as np,pandas as pd,json,time,hashlib,argparse
from pathlib import Path
R=OUT.parent
def check(ok,msg):
    if not ok:raise ValueError(msg)

def run(smoke):
    dest=R/('E14_check' if smoke else 'E14_complete')
    dest.mkdir(exist_ok=True)
    sig=hashlib.sha256()
    for f in ['e14_complete','e14_policy','e13b','e11','e12b']:
        sig.update(Path('jcal',f+'.py').read_bytes())
    for f in [R/'E14/budget.csv',R/'E13b_replay/metrics.csv']:
        sig.update(f.read_bytes())
    marker=dest/'signature.txt'
    if marker.exists():check(marker.read_text()==sig.hexdigest(),'Input changed; archive previous output first')
    marker.write_text(sig.hexdigest())
    old=pd.read_csv(R/'E14/budget.csv').set_index(['course','draw','level','method','budget'])
    rep=pd.read_csv(R/'E13b_replay/metrics.csv').set_index(['course','draw','level','method','budget'])
    check(old.index.is_unique and rep.index.is_unique and len(old)==1512 and len(rep)==2646,'input counts')
    files=[];seen=set()
    for i,(course,meta) in enumerate(pd.read_csv(CACHE/'enrollments.csv').groupby('presentation')):
        module=course[:3]
        if module in seen or (seen and smoke):continue
        seen.add(module)
        panel,e,_=load_panel(CACHE,meta,'56d','exposed')
        sim=SplitSimulator(panel,e,'balanced',np.random.default_rng([2026121503,i,0]))
        truth=sim.base.tocsr().getnnz(1);n=len(panel);k=int(np.ceil(.2*n));ref=ranks(truth)<k
        params=json.loads((R/'E12b_30'/f'{module}.json').read_text())
        for d in ([0] if smoke else [0,14,29]):
            seed=int(np.random.SeedSequence([2026121503,i,d]).generate_state(1)[0])
            obs,key=project(sim,seed);rec=Recovery(obs)
            a,b,j,cell=features(obs);V=obs.visits.T.toarray().astype(bool);deg=V.sum(1)
            base=a,b,np.array(params['prob'])[cell],V,deg,deg[a]+deg[b],(obs.visits.T@obs.visits).toarray()[a,b],rec.type_code
            graph=pd.read_parquet(R/'E10_30'/f'{course}_balanced_{d:02}.parquet').groupby(['level','condition'])
            for level in ([.5] if smoke else [0,.25,.5]):
                f=dest/f'{course}_{d}_{int(level*100)}.csv';files.append(f)
                if f.exists() and len(pd.read_csv(f))==6*len(budgets)*3+7:
                    print('Resume',f.name,flush=True);continue
                rows=[]
                def record(protocol,method,stage,q,width,rate,target,query_s=0,pair_s=0,solver_s=0,status='-',source='new'):
                    rows.append(dict(module=module,course=course,draw=d,level=level,protocol=protocol,method=method,stage=stage,budget=q,
                        width=width,cert=rate,target=target,false_cert=0,query_s=query_s,pair_s=pair_s,solver_s=solver_s,status=status,source=source))
                def rates(z):
                    check(not (((z==1)&~ref)|((z==-1)&ref)).any(),'false certificate')
                    return np.mean(z!=0),np.mean(z[ref]==1)
                initial=list(map(tuple,key[:int(len(key)*level+.5)]))
                bounds=rec.bounds(initial,len(obs.types)//2)
                checks,_,_=certify(obs,bounds,[.1,.2,.3],36)
                _,mar,orig=checks[1]
                width=(bounds.estimate-bounds.binary_low).mean()
                for name,z in [('Original',orig),('Marginal',mar)]:
                    record('fixed',name,'initial',0,width,*rates(z))
                for cond in ['I2','I3','I4']:
                    g=graph.get_group((level,cond)).sort_values('learner_row')
                    check(np.array_equal(g.reference,truth),'E10 reference')
                    z=classify(g.lower.to_numpy(),g.upper.to_numpy(),k)
                    if cond=='I2':check(np.array_equal(z,mar),'I2 mismatch')
                    record('controlled',cond,'Graph+Marginal',0,(g.upper-g.lower).mean(),*rates(z),source='E10')
                for st in ['Pairwise','Joint']:
                    rr=rep.loc[course,d,level,'Active-'+st,0]
                    record('fixed',st,'initial',0,width,rr.cert_rate,rr.in_rate,0,rr.pair_seconds,rr.solver_seconds,rr.status,'E13B')
                for policy in ['DAPA-Active','No-negative','No-boundary','No-utility','Proxy-only','Co-visit']:
                    pos=initial.copy();no=set()
                    for r in list(trial(obs,key,ref,level,params,seed,policy,base)):
                        q=r['step']
                        if q:
                            edge=(r['a'],r['b'])
                            if r['answer']:pos.append(edge)
                            elif policy!='No-negative':no.add(edge)
                        if q not in budgets:continue
                        z=np.frombuffer(r['state'],np.int8)
                        cr,ir=rates(z)
                        if policy in ['DAPA-Active','No-negative','No-boundary','No-utility']:
                            prev=old.loc[course,d,level,policy,q]
                            check(np.allclose([cr,ir],[prev.cert,prev.target]),'E14 marginal replay mismatch')
                        w=r['width'];qs=r['seconds']
                        record('budget',policy,'Marginal',q,w,cr,ir,qs)
                        if not q or policy=='DAPA-Active':
                            for st in ['Pairwise','Joint']:
                                rr=rep.loc[course,d,level,'Active-'+st,q]
                                check(rr.false_cert==0,'E13B false certificate')
                                record('budget',policy,st,q,w,rr.cert_rate,rr.in_rate,qs,rr.pair_seconds,rr.solver_seconds,rr.status,'E13B')
                        else:
                            tight,joint,pt,jt,status=evaluate(obs,pos,no,k,z)
                            check(not np.any((z!=0)&(tight!=z)) and not np.any((tight!=0)&(joint!=tight)),'regression')
                            record('budget',policy,'Pairwise',q,w,*rates(tight),qs,pt)
                            record('budget',policy,'Joint',q,w,*rates(joint),qs,pt,jt,status)
                check(len(rows)==115,'incomplete')
                pd.DataFrame(rows).to_csv(f.with_suffix('.tmp'),index=False)
                f.with_suffix('.tmp').replace(f)
                print(f'[{len(files)}/{1 if smoke else 63}]',f.name,flush=True)
    x=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    keys=['protocol','method','stage','budget']
    check(len(x)==(115 if smoke else 7245) and not x.duplicated(['course','level','draw']+keys).any() and x.false_cert.sum()==0,'output validation')
    x.to_csv(dest/'metrics.csv',index=False)
    x.groupby(keys)[['width','cert','target','query_s','pair_s','solver_s']].mean().to_csv(dest/'summary.csv')
    b=x.query("protocol=='budget'").copy()
    ix=['course','draw','level','stage','budget']
    p=b.merge(b[b.method=='DAPA-Active'][ix+['cert','target']],on=ix,suffixes=('','_active'),validate='m:1')
    for c in ['cert','target']:p[c+'_gain_pp']=100*(p[c+'_active']-p[c])
    p.to_csv(dest/'paired.csv',index=False)
    t=b.pivot(index=['course','draw','level','method','stage'],columns='budget',values='cert')[budgets]
    t['auc6']=np.trapezoid(t.values,budgets,axis=1)/200
    t.to_csv(dest/'auc.csv')
    print('Completed',len(x),'rows',dest)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    validate()
    run(args.smoke)

