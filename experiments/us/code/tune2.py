import sys,numpy as np,ev,ego,sets,multiprocessing as mp
V=[("new",{}),("kup12",dict(kup=12)),("kup3 kdn100",dict(kup=3,kdn=100)),("qs.015",dict(qs=.015)),("low.35",dict(low=.35))]
def f(a):
    (nm,kw),n=a; p=ev.prep(n); cn,q,_=ego.load(n); o=np.r_[0,np.cumsum(cn)]; N0=4500 if n[:2] in("d1","d3","d5") else 0; sl=range(N0,min(N0+3300,len(cn))); e=ego.Ego(*ev.CAM,**kw)
    s=np.array([e.step(q[o[i]:o[i+1]].astype(float))[1] for i in sl]); return nm,n,s,(p["vtrue"]*p["dt"])[sl.start:sl.stop],p["ego_c"][sl.start:sl.stop,1]
def rep(nm,rs):
    o=[];A=[]
    for s,T in rs:
        W=100; k=len(T)//W; a=T[:k*W].reshape(k,W).sum(1); b=1.2*s[:k*W].reshape(k,W).sum(1); m=a>30; r=np.log(np.maximum(b[m],1)/a[m]); A+=list(r); o.append("%.2f"%(b.sum()/a.sum()))
    A=np.array(A); print(f"{nm:12s} total ratio per drive",o,"| 10 s windows: median %.2f, scatter p10-p90 %.2f-%.2f, share off by >25%%: %.0f%%"%(np.exp(np.median(A)),*np.exp(np.percentile(A,[10,90])),100*np.mean(abs(A-np.median(A))>.25)),flush=True)
if __name__=="__main__":
    pick=V[int(sys.argv[1]):int(sys.argv[2])]
    with mp.get_context("fork").Pool(int(sys.argv[3])) as P: R=P.map(f,[(v,n) for v in pick for n in sets.DEV],chunksize=1)
    rep("before",[(r[4],r[3]) for r in R if r[0]==pick[0][0]])
    for v in pick: rep(v[0],[(r[2],r[3]) for r in R if r[0]==v[0]])
