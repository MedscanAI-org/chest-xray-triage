import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
W='/mnt/user-data/uploads/x-ray-classifier/phone-demo/server-package/work/'
L=[json.loads(l) for l in open(W+'runs/exp015_raddino_728_final_abnormal/log.jsonl')][-1]
val={'nih':L['per_class'], **{k:v['per_class'] for k,v in L['other'].items()}}
rng=np.random.default_rng(0)
def wilson(k,n,z=1.96):
    if n==0: return (np.nan,np.nan)
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return c-h,c+h
def boot_auc(y,p,B=2000):
    n=len(y); idx=rng.integers(0,n,(B,n)); out=[]
    # fast AUC via ranks
    from scipy.stats import rankdata
    for i in idx:
        yy=y[i]; 
        if yy.min()==yy.max(): continue
        r=rankdata(p[i]); n1=yy.sum(); n0=len(yy)-n1
        out.append((r[yy==1].sum()-n1*(n1+1)/2)/(n1*n0))
    return np.percentile(out,[2.5,97.5])
rows=[]
def load(exp,src):
    z=np.load(f'{W}evals/{exp}_test/preds_{src}_test.npz',allow_pickle=True); return z['P'],z['Y'],list(z['labels'])
for src in ['vindr','tb','chexpert','nih']:
    P,Y,lab=load('exp015',src)
    for j,l in enumerate(lab):
        m=Y[:,j]>=0; y=Y[m,j].astype(int); p=P[m,j]
        if y.sum()<15 or (1-y).sum()<15: continue
        B=2000 if len(y)<5000 else 300
        auc=roc_auc_score(y,p); lo,hi=boot_auc(y,p,B)
        r=dict(set=src,label=l,n=len(y),pos=int(y.sum()),auc=auc,auc_lo=lo,auc_hi=hi)
        v=val.get(src,{}).get(l)
        if v:
            for tag in ['thr_eq','thr_sens90']:
                t=v[tag]; pr=p>=t
                tp=int((pr&(y==1)).sum()); tn=int((~pr&(y==0)).sum()); npos=int(y.sum()); nneg=len(y)-npos
                r[tag]=t; r[tag+'_sens']=tp/npos; r[tag+'_spec']=tn/nneg
                r[tag+'_sens_ci']=wilson(tp,npos); r[tag+'_spec_ci']=wilson(tn,nneg)
            r['val_pos']=v['n_pos']
        rows.append(r)
df=pd.DataFrame(rows); df.to_pickle('ci.pkl')
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
f=lambda c:f"{c[0]:.3f}-{c[1]:.3f}"
for _,r in df.iterrows():
    s=f"{r['set']:9s}{r['label']:19s} n={r['n']:5d} pos={r['pos']:5d} AUC {r['auc']:.3f} ({r['auc_lo']:.3f}-{r['auc_hi']:.3f})"
    if 'thr_eq' in r and r['thr_eq']==r['thr_eq']:
        s+=f" | val-eq thr {r['thr_eq']:.3f}: sens {r['thr_eq_sens']:.3f} ({f(r['thr_eq_sens_ci'])}) spec {r['thr_eq_spec']:.3f} ({f(r['thr_eq_spec_ci'])}) | val-s90: sens {r['thr_sens90_sens']:.3f} spec {r['thr_sens90_spec']:.3f} valpos {int(r['val_pos'])}"
    print(s)
# teacher vs student paired, Abnormal on vindr and mean-of-findings
for src in ['vindr','tb','nih']:
    P,Y,lab=load('exp015',src); P2,Y2,_=load('exp016',src); assert (Y==Y2).all()
    j=lab.index('Abnormal'); m=Y[:,j]>=0; y=Y[m,j].astype(int); a,b=P[m,j],P2[m,j]
    n=len(y); d=[]
    for _ in range(1000 if n<5000 else 200):
        i=rng.integers(0,n,n)
        if y[i].min()==y[i].max(): continue
        d.append(roc_auc_score(y[i],a[i])-roc_auc_score(y[i],b[i]))
    print('Abnormal teacher-student AUC diff',src, round(roc_auc_score(y,a)-roc_auc_score(y,b),3), np.round(np.percentile(d,[2.5,97.5]),3), 'student auc',round(roc_auc_score(y,b),3))
