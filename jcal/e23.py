from .e13a import *
root=OUT.parent;dest=root/'E23';dest.mkdir(exist_ok=True)
structure=pd.read_csv('outputs/dapa_advanced_main/E1_course_structure.csv').query("window=='56d' and cohort=='exposed'").groupby('presentation').first()
cert=pd.read_csv(root/'E11_30/metrics.csv').query('disclosure==0.5').groupby(['course','method']).cert_rate.mean().unstack()
loss=pd.read_csv(root/'E12b_30/paired.csv').query("disclosure==0.5 and method=='B07'").groupby('course').mae_B04.mean()
rows=[]
for course,meta in pd.read_csv(CACHE/'enrollments.csv').groupby('presentation'):
    panel,e,_=load_panel(CACHE,meta,'56d','exposed')
    sim=SplitSimulator(panel,e,'balanced',np.random.default_rng(0))
    V=sim.base.tocsr();m=V.shape[1];p=V.getnnz(0)/V.nnz
    r=np.sort(V.getnnz(1));k=int(np.ceil(.2*len(r)))
    rows.append(dict(course=course,module=course[:3],catalog=structure.loc[course,'catalog_resources'],types=structure.loc[course,'catalog_types'],accessed=m,
       concentration=p@p,density=((V.T@V).nnz-m)/(m*(m-1)),boundary_ties=np.mean(r==r[k-1]),iqr=np.ptp(np.quantile(r,[.25,.75])),
       mae=loss[course],gain=cert.loc[course,'JointBudgeted']-cert.loc[course,'Marginal']))
x=pd.DataFrame(rows);assert len(x)==22 and not x.isna().any().any()
x.to_csv(dest/'structure.csv',index=False)
x.corr(method='spearman',numeric_only=True)[['mae','gain']].to_csv(dest/'course_rho.csv')
x.groupby('module').mean(numeric_only=True).corr(method='spearman')[['mae','gain']].to_csv(dest/'module_rho.csv')
