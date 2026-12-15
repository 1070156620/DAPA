"""E20 resource audit. Run from project root. No import of e20 (runs on import)."""
import argparse, hashlib, json, multiprocessing as mp, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import psutil
from . import e11
from .e12b import CACHE, OUT, project, features, load_panel, SplitSimulator, Recovery, ranks
from .e13a import trial, classify
from dapa.provenance import Observation, rank_bounds

R=OUT.parent
clock=time.perf_counter

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def worker(pipe,obs,key,ref,params,method,factor):
    try:
        proc=psutil.Process()
        initial=proc.memory_info()
        calls=[]; pair_time=0.; solve_stage=0.; prep=0.
        start=clock()
        k=int(ref.sum())
        if method=='Active':
            a,b,_,cell=features(obs)
            V=obs.visits.T.toarray().astype(bool)
            deg=V.sum(1)
            base=a,b,np.array(params['prob'])[cell],V,deg,deg[a]+deg[b],(obs.visits.T@obs.visits).toarray()[a,b],Recovery(obs).type_code
            prep=clock()-start
            for row in trial(obs,key,ref,.5,params,2005,'DAPA-Active',base):
                if row['step']==0: baseline=row['cert']
                if row['step']==10:break
            require(row['step']==10,'candidate exhaustion')
            z=np.frombuffer(row['state'],np.int8)
            extra=row['cert']-baseline
        else:
            known=key[:int(len(key)*.5+.5)]
            b=Recovery(obs).bounds(known,len(obs.types)//2)
            low,high=rank_bounds(b.binary_low,b.estimate)
            z=np.where(high<=k,1,np.where(low>k,-1,0))
            baseline=np.count_nonzero(z)
            extra=0
            if method in ('Pairwise','Joint'):
                tick=clock()
                ids=np.flatnonzero(z==0)
                for ix,s,p in e11.pair(obs,b,ids):
                    low[ix]=s.sum(1);high[ix]=p.sum(1)
                z=np.where(high<=k,1,np.where(low>k,-1,0))
                pair_time=clock()-tick
                extra=np.count_nonzero(z)-baseline
            if method=='Joint':
                tick=clock()
                baseline=np.count_nonzero(z)
                unresolved=np.flatnonzero(z==0)
                if len(unresolved):
                    V=obs.visits[:,b.unknown_columns].toarray().astype(bool)
                    u=b.estimate; rank=ranks(u)+1
                    # Override only the time limit in this isolated child.
                    original=e11.milp
                    def timed(*args,**kwargs):
                        kwargs['options']=dict(kwargs['options'],time_limit=.5*factor)
                        return original(*args,**kwargs)
                    e11.milp=timed
                    for worst in [False,True]:
                        pool=unresolved[(rank[unresolved]<=k)==worst]
                        if not len(pool):continue
                        gap=high[pool]-k if worst else k+1-low[pool]
                        i=pool[np.argmin(gap)]
                        _,s,p=next(e11.pair(obs,b,np.array([i])))
                        begin=clock()
                        val,flag=e11.solve(V,b.type_code[b.unknown_columns],u,i,np.flatnonzero(p[0]&~s[0]),worst)
                        calls.append(dict(row=int(i),worst=worst,status=flag,seconds=clock()-begin))
                        if val is not None:
                            if worst:high[i]=rank[i]+val
                            else:low[i]=rank[i]-val
                    z=np.where(high<=k,1,np.where(low>k,-1,0))
                extra=np.count_nonzero(z)-baseline
                solve_stage=clock()-tick
        elapsed=clock()-start
        end=proc.memory_info()
        require(not (((z==1)&~ref)|((z==-1)&ref)).any(),'false certificate')
        require(extra>=0,'certificate loss')
        stage={'Marginal':elapsed,'Pairwise':pair_time,'Joint':solve_stage,'Active':elapsed}[method]
        pipe.send(dict(method=method,factor=factor,budget=10 if method=='Active' else 0,
            seconds=elapsed,prep_s=prep,pair_s=pair_time,joint_s=solve_stage,stage_s=stage,
            start_rss_MB=initial.rss/1e6,peak_MB=end.peak_wset/1e6,
            peak_above_prior_peak_MB=(end.peak_wset-initial.peak_wset)/1e6,
            certified=int(np.count_nonzero(z)),target_in=int((z==1).sum()),baseline=int(baseline),
            extra=int(extra),extra_per_stage_s=extra/stage if stage and method!='Marginal' else None,
            false_cert=0,calls=calls))
    except BaseException:
        pipe.send(dict(error=traceback.format_exc()))
    finally:pipe.close()

def isolated(*args):
    ctx=mp.get_context('spawn')
    reader,writer=ctx.Pipe(duplex=False)
    child=ctx.Process(target=worker,args=(writer,*args))
    child.start();writer.close()
    try:result=reader.recv()
    finally:reader.close();child.join()
    require(child.exitcode==0 and 'error' not in result,result.get('error','child failed'))
    return result

def run(smoke):
    out=R/('E20_smoke' if smoke else 'E20_complete')
    out.mkdir(exist_ok=True)
    legacy=pd.read_csv(R/'E20/timing.csv')
    require(len(legacy)==54,'legacy rows')
    data=pd.read_csv(CACHE/'enrollments.csv')
    files=[]
    selected=legacy[legacy.factor==1].copy()
    if smoke:selected=selected.iloc[:1]
    for ii,(_,spec) in enumerate(selected.iterrows(),1):
        course=spec.course;n=int(spec.n);g=int(spec.groups)
        panel,e,_=load_panel(CACHE,data[data.presentation==course],'56d','exposed')
        sim=SplitSimulator(panel,e,'balanced',np.random.default_rng(2001))
        orig,key=project(sim,2002)
        ids=np.arange(n) if spec['real'] else np.random.default_rng(2003).choice(len(panel),n,replace=n>len(panel))
        ref=ranks(sim.base.tocsr().getnnz(1)[ids])<int(np.ceil(.2*n))
        t=Recovery(orig).type_code
        blocks=np.random.default_rng(2004).integers(0,4,len(t));blocks[key[:,1]]=blocks[key[:,0]]
        obs=Observation(orig.visits[ids],(4*t+blocks%g).astype(str))
        params=json.loads((R/'E12b_30'/f'{course[:3]}.json').read_text())
        require(len(t)==spec.m and np.isclose(len(features(obs)[0])*2/(len(t)*(len(t)-1)),spec.density),'scenario mismatch')
        factors=[1,2,5,10] if spec['real'] and g==1 else [1]
        repeats=3 if spec['real'] and g==1 else 1
        for rep in range(repeats):
            jobs=[('Marginal',1),('Pairwise',1),('Active',1)]+[('Joint',f) for f in factors]
            np.random.default_rng([2020,rep,ii]).shuffle(jobs)
            for method,f in jobs:
                path=out/f'case_{ii:02}_{rep}_{method}_{f}.json'
                files.append(path)
                if path.exists():continue
                r=isolated(obs,key,ref,params,method,f)
                if method=='Pairwise':require(r['extra']==spec.extra_pair,'pair gain mismatch')
                if method=='Active':require(r['certified']==spec.active_cert,'active mismatch')
                r.update(case=ii,course=course,n=n,real=bool(spec['real']),distinct_rows=len(np.unique(ids)),m=len(t),
                    groups=g,density=float(spec.density),rep=rep,cert_rate=r['certified']/n)
                tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(r),encoding='utf8');tmp.replace(path)
            print(f'[{ii}/{len(selected)}] {course} n={n} blocks={g} repeat={rep+1}/{repeats}',flush=True)
    rows=[];logs=[]
    for path in files:
        r=json.loads(path.read_text(encoding='utf8'))
        for call in r.pop('calls'):
            logs.append(dict(case=r['case'],course=r['course'],factor=r['factor'],rep=r['rep'],**call))
        rows.append(r)
    x=pd.DataFrame(rows)
    require(len(x)==(4 if smoke else 231) and not x.duplicated(['case','rep','method','factor']).any(),'row count')
    for _,part in x.groupby(['case','rep']):
        ref=part[part.method!='Joint'].set_index('method').certified
        require((part.loc[part.method.isin(['Pairwise','Active']),'baseline']==ref['Marginal']).all(),'marginal mismatch')
        require((part.loc[part.method=='Joint','baseline']==ref['Pairwise']).all(),'pair mismatch')
    x.to_csv(out/'timing.csv',index=False)
    calls=pd.DataFrame(logs,columns=['case','course','factor','rep','row','worst','status','seconds'])
    calls.to_csv(out/'calls.csv',index=False)
    x.query('factor==1 and rep==0').groupby(['method','real','n'])[['seconds','peak_MB','extra','stage_s','extra_per_stage_s']].median().to_csv(out/'scale.csv')
    report=[]
    for f,block in x.query("real and groups==1 and method=='Joint'").groupby('factor'):
        s=calls[(calls.factor==f)&calls.case.isin(block.case)].status
        solved=int((s=='optimal').sum());timeout=int((s=='timeout').sum());total=solved+timeout
        report.append(dict(factor=f,limit_s=.5*f,scenarios=len(block),optimal=solved,timeout=timeout,
            skipped=int((s=='size_limit').sum()),trivial=int((s=='trivial').sum()),
            success_rate=solved/total if total else None,timeout_rate=timeout/total if total else None,
            mean_extra=block.extra.mean(),extra_per_s=block.extra.sum()/block.joint_s.sum(),median_joint_s=block.joint_s.median()))
    if report:pd.DataFrame(report).to_csv(out/'budget.csv',index=False)
    print('Completed',len(x),'rows',out)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--smoke',action='store_true')
    run(ap.parse_args().smoke)

