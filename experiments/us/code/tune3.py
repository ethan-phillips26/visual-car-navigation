import sys,numpy as np,ev,ego,sets,multiprocessing as mp
V=[("new",{}),("fs.0007",dict(fs=.0007)),("fs.003",dict(fs=.003)),("fs.006",dict(fs=.006)),("fw.1",dict(fw=.1)),("fw.01",dict(fw=.01)),("fw.1 fs.003",dict(fw=.1,fs=.003))]
W0={"d1_night_city":((4900,1500),(6900,1200)),"d2_city":((300,1500),(5500,900)),"d3_mixed":((0,900),(6300,900)),"d4_rav4":((0,1500),),"d5_mixed":((0,900),(10300,1000))}
def f(a):
    (nm,kw),n,(k0,m)=a; p=ev.prep(n); cn,q,_=ego.load(n); o=np.r_[0,np.cumsum(cn)]; e=ego.Ego(*ev.CAM,**kw); e.foe=p["ego_s"][-1,3:].copy(); e.P[:]=1e-5
    D=p["obd"]; H=p["head"]; r=np.array([e.step(q[o[i]:o[i+1]].astype(float),D[i])[0] for i in range(k0,min(k0+m,len(cn)))]); k1=k0+len(r); tr=np.diff(H)[k0:k1]; tr=np.r_[tr,np.zeros(len(r)-len(tr))]; E=np.cumsum(r-tr); G=np.cumsum(tr); k=np.arange(0,len(E)-50,25); return nm,np.degrees(E[k+50]-E[k]),np.degrees(abs(G[k+50]-G[k]))
if __name__=="__main__":
    with mp.get_context("fork").Pool(18) as P: R=P.map(f,[(v,n,w) for v in V for n in W0 for w in W0[n]],chunksize=1)
    for nm,_ in V:
        x=np.concatenate([r[1] for r in R if r[0]==nm]);g=np.concatenate([r[2] for r in R if r[0]==nm]); t=g>25
        print(f"{nm:14s} 5 s turn error: straight rms {np.sqrt((x[~t]**2).mean()):.2f} max {abs(x[~t]).max():.0f} | turns ({t.sum()}) rms {np.sqrt((x[t]**2).mean()):.1f} p90 {np.percentile(abs(x[t]),90):.1f} max {abs(x[t]).max():.0f} deg")
