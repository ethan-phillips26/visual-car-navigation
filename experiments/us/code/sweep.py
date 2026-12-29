import sys,time,numpy as np,ev,sets,roads,mapf,multiprocessing as mp
def run(cfgs,procs,seeds=8,modes=("obd+fus","obd+cam")):
    R0=roads.load(ev.S+"/osm/sf.json")
    for nm,kw in cfgs:
        kw=dict(kw); mk={k:kw.pop(k) for k in list(kw) if k in("sp","sa","keep_right")}; ev.M=mapf.Map(*R0,**mk); t=time.time()
        with mp.get_context("fork").Pool(procs) as P: R=P.map(ev.one,[(n,m,s,dict(kw)) for n in sets.DEV for m in modes for s in range(seeds)],chunksize=1)
        o=f"{nm:22s}"
        for m in modes:
            X=np.array([[np.median([r[3][i] for r in R if r[0]==n and r[1]==m]) for i in(0,1,2)] for n in sets.DEV]); w=max(r[3][2] for r in R if r[1]==m); e=np.concatenate([r[4][::10] for r in R if r[1]==m])
            o+=f" | {m[4:]} med {X[:,0].mean():5.1f} p95 {X[:,1].mean():5.1f} max {X[:,2].mean():4.0f} worst {w:4.0f} lost {sum(r[3][2]>300 for r in R if r[1]==m)}/{sum(r[1]==m for r in R)} rms<300 {np.sqrt((np.minimum(e,300)**2).mean()):5.1f}"
        print(o,"%.0fs"%(time.time()-t),flush=True)
r=np.radians
G=dict(f1=[("r09 n4000",dict(rate=.09,n=4000)),("r09 ss.03",dict(rate=.09,sscale=.03))],f2=[("r09 tg.06",dict(rate=.09,tgain=.06)),("r09 dr.02",dict(rate=.09,drift=.02))],cam=[("base",{}),("rw.006",dict(rw_scale=.006)),("rw.0015",dict(rw_scale=.0015))],cam2=[("ss.03",dict(sscale=.03)),("pos_n.15",dict(pos_n=.15)),("pos_n.3",dict(pos_n=.3))],
r=[("rate.06",dict(rate=.06)),("rate.09",dict(rate=.09)),("rate.18",dict(rate=.18))],t=[("tgain.06",dict(tgain=.06)),("tgain.03",dict(tgain=.03)),("tgain.2",dict(tgain=.2))],
c=[("sp4",dict(sp=4.)),("sp7",dict(sp=7.)),("sa5",dict(sa=r(5)))],d=[("drift.02",dict(drift=.02)),("drift.005",dict(drift=.005)),("n5000",dict(n=5000))],x=[("base",{}),("sscale.03",dict(sscale=.03)),("yaw_n.15",dict(yaw_n=.15))])
if __name__=="__main__":
    ms=sys.argv[2].split(",")
    for g in sys.argv[3:]: run(G[g],int(sys.argv[1]),6,ms)
