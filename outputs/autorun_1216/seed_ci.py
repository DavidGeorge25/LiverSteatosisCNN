import pandas as pd, numpy as np, sys
sys.path.insert(0,'.')
from mashpath.hitl.opgrid import table
S='outputs/hitl/floorcal_sel_fir/'
L=lambda *n:[S+x+'.pkl' for x in n]
d=pd.read_pickle(L('r8')[0]); print(d[d.set=='work'].columns[:14].tolist()); 
print({c:d[d.set=='work'][c].nunique() for c in ['slide','id','batch'] if c in d})
base={'r8 s0,1':L('r8','r8_s1'),'r8 s0-3':L('r8','r8_s1','r8_corr_s2','r8_corr_s3')}
for n in ['r8','r8_s1','r8_corr_s2','r8_corr_s3']:
    t=table(L(n)); x=t[(t.t==.5)&(t.a==150)].iloc[0]; print(n, {k:round(float(v),3) for k,v in x.items()})
def wk(p,t,a):
    w=pd.read_pickle(p); w=w[w.set=='work'].sort_values('tile_id').reset_index(drop=True)
    return w,w[f'fat_{t}_{a}'].values,w[f'int_{t}_{a}'].values,w.ref_px.values
def pooled(Z,c): return np.mean([2*(c@i)/((c@f)+(c@r)) for _,f,i,r in Z],axis=0)
rng=np.random.default_rng(0)
w0=wk(base['r8 s0,1'][0],.5,150)[0]; col='slide' if 'slide' in w0 else 'slide_id'
sl=pd.factorize(w0[col])[0]; n=sl.max()+1
C=rng.multinomial(n,np.ones(n)/n,size=10000)[:,sl].astype(float); one=np.ones((1,len(sl)))
cands={'r8ens':[('r8ens',.5,150),('r8ens',.6,50)],'tta':[('r8ens_tta4',.5,100)],'r9negens':[('r9negens',.5,150),('r9negens',.3,0)],
 'r8ens4':[('r8ens4',.5,150),('r8ens4',.4,50)],'bf':[('r8bf48ens',.5,50)],'mix4':[('mix4',.5,150),('mix4',.5,50)],'r11':[('r11vesens',.5,0)],'r12':[('r12microens',.5,150)]}
for bn,bp in base.items():
    B=[wk(p,.5,150) for p in bp]; pb=pooled(B,C); print('\nbase',bn,round(pooled(B,one)[0],3))
    for v in cands.values():
        for name,t,a in v:
            Z=[wk(L(name)[0],t,a)]; assert (Z[0][0].tile_id.values==B[0][0].tile_id.values).all()
            dd=pooled(Z,C)-pb; print(f"{name:12s} t{t} a{a}: {pooled(Z,one)[0]:.3f}  d {pooled(Z,one)[0]-pooled(B,one)[0]:+.3f} [{np.percentile(dd,2.5):+.3f},{np.percentile(dd,97.5):+.3f}]")
