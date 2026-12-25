import numpy as np, pandas as pd
from sklearn.metrics import roc_curve
W='/mnt/user-data/uploads/x-ray-classifier/phone-demo/server-package/work/'
rng=np.random.default_rng(1)
def eer(y,p):
    f,t,_=roc_curve(y,p); i=np.argmin(np.abs(t-(1-f))); return (t[i]+1-f[i])/2
def s90(y,p):
    f,t,_=roc_curve(y,p); i=np.argmax(t>=0.9); return 1-f[i]
for exp in ['exp015','exp016']:
  for src,labs in [('vindr',['Abnormal']),('tb',['Abnormal','Tuberculosis'])]:
    z=np.load(f'{W}evals/{exp}_test/preds_{src}_test.npz',allow_pickle=True); P,Y,lab=z['P'],z['Y'],list(z['labels'])
    for l in labs:
        j=lab.index(l); m=Y[:,j]>=0; y=Y[m,j].astype(int); p=P[m,j]; n=len(y)
        e=[];s=[]
        for _ in range(1000):
            i=rng.integers(0,n,n); e.append(eer(y[i],p[i])); s.append(s90(y[i],p[i]))
        print(exp,src,l,'EER-point %.3f (%.3f-%.3f)  spec@sens90 %.3f (%.3f-%.3f)'%(eer(y,p),*np.percentile(e,[2.5,97.5]),s90(y,p),*np.percentile(s,[2.5,97.5])))
d=pd.read_csv(W+'xai/exp015b/per_box.csv')
print(d.groupby('method').size().to_dict(), d.image.nunique(),'images')
def wil(k,n,z=1.96):
    p=k/n; dd=1+z*z/n; c=(p+z*z/(2*n))/dd; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/dd; return c-h,c+h
for m,g in d.groupby('method'):
    k=g.hit.sum(); n=len(g); print(m,'hit %.3f (%.3f-%.3f) energy %.3f iou %.3f drop %.3f'%(k/n,*wil(k,n),g.energy.mean(),g.iou.mean(),g['drop'].mean()))
pv=d.pivot_table(index=['image','label'],columns='method',values='hit',aggfunc='first')
for a,b in [('contrib','gradcam'),('contrib','hirescam'),('contrib','attention')]:
    x=pv[a].values-pv[b].values; n=len(x); bs=[x[rng.integers(0,n,n)].mean() for _ in range(2000)]
    b10=int(((pv[a]==1)&(pv[b]==0)).sum()); b01=int(((pv[a]==0)&(pv[b]==1)).sum())
    from scipy.stats import binomtest
    print(a,'-',b,'diff %.3f (%.3f to %.3f)'%(x.mean(),*np.percentile(bs,[2.5,97.5])),'discordant',b10,b01,'McNemar exact p=%.2g'%binomtest(b10,b10+b01,0.5).pvalue)
print(d[d.method=='contrib'].groupby('label').agg(n=('hit','size'),hit=('hit','mean'),box=('box_share','mean')).round(3))
