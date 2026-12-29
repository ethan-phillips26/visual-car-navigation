"""usage: ev.py SET|drives modes seeds [key=val filter options]. modes: comma list of speed+yaw, e.g. obd+cam,obd+fus,cam+cam,obd+gyro"""
import sys,os,time,pickle,numpy as np,multiprocessing as mp
S=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,S+"/code"); import sets,data,ego,roads,mapf,glob
CAM=(455.,290.75,218.25)
def obd(t,v,tq,seed=0,hz=3.,lat=.2,gain=1.03):
    """Speed as an OBD-II adapter would give it: whole km/h rounded down, 3 readings a second, 0.2 s late, reading 3% high."""
    tk=np.arange(t[0],t[-1]+1,1/hz); val=np.floor(np.interp(tk,t,v)*3.6*gain)/3.6
    return val[np.clip(np.searchsorted(tk,tq-lat,side="right")-1,0,len(tk)-1)]
def prep(n,part=None):
    """per 0.1 s pair: time, obd distance, camera yaw, camera distance, gyro, truth"""
    f=f"{S}/ego/{n}.npz"
    if os.path.exists(f): return dict(np.load(f))
    r={**sets.DEV,**sets.HELD}[n]; d=data.build(*r); D=data.segdirs(*r); fr=np.r_[0,np.cumsum(d["frames"])]; idx=[]
    ps=sorted(glob.glob(f"{S}/tracks/{n}_*.npz")); assert len(ps)==len(D),(n,len(ps),len(D))
    q=[];cn=[]
    for k,p in enumerate(ps): x=np.load(p); idx+=list(fr[k]+x["i"]); q.append(x["q"]); cn.append(x["n"])
    idx=np.array(idx); cn=np.concatenate(cn); q=np.concatenate(q); o=np.r_[0,np.cumsum(cn)]; t=d["t"]; j=np.minimum(idx+2,len(t)-1); 
    # one row per pair, ends at frame j
    dt=np.r_[.1,np.diff(t[j])]; v=obd(t,d["speed"],t[j]); do=v*dt; out={}
    for nm,ds in(("s",do),("c",None)):
        if part and nm!=part: continue
        if not part and os.path.exists(f"{S}/ego/{n}_{nm}.npy"): out["ego_"+nm]=np.load(f"{S}/ego/{n}_{nm}.npy"); continue
        e=ego.Ego(*CAM); out["ego_"+nm]=np.array([(*e.step(q[o[i]:o[i+1]].astype(float),None if ds is None else ds[i]),*e.foe) for i in range(len(cn))])
        if part: np.save(f"{S}/ego/{n}_{nm}.npy",out["ego_"+nm]); return
    g=np.interp(t[j]-dt/2,t,-d["gyro"][:,2])
    out.update(t=t[j],dt=dt,obd=do,gyro=g,truth=d["truth"][j],head=d["head"][j],vtrue=d["vtrue"][j],can=d["speed"][j]*dt,wheelyaw=0,n=cn); np.savez(f,**out); return out
def fuse(p,cam,dist):
    """Gyro for turning; the camera and quiet stops hold the gyro's zero. "Stopped" needs zero speed AND a quiet gyro: OBD reads 0 while creeping."""
    D=np.radians; b=0.;P=D(6.)**2; y=np.zeros(len(dist)); g=p["gyro"]; dt=p["dt"]; first=True
    for i in range(len(y)):
        P+=D(.03)**2*dt[i]; w=g[max(i-9,0):i+1]; quiet=len(w)==10 and (dist[i-9:i+1]<=0).all() and w.std()<D(.2)
        if quiet and (first or abs(w.mean()-b)<D(1.)): R=D(.15)**2; z=w.mean(); first=False
        else:
            c=cam[i,0]/dt[i]; z=g[i]-c; R=(D(1.2)+.15*abs(c))**2/max(cam[i,2],.05)**2
            if dist[i]<=.1 or cam[i,2]<.25: R=np.inf
            else: R*=max(1.,(z-b)**2/(4*(P+R)))**2  # doubtful readings count less, but are never shut out
        if np.isfinite(R): K=P/(P+R); b+=K*(z-b); P*=1-K
        r=g[i]-b; y[i]=0. if quiet or (dist[i]<=0 and abs(r)<D(.7)) else r*dt[i]
    return y
def inputs(p,mode):
    a,b=mode.split("+"); cam=p["ego_s"] if a!="cam" else p["ego_c"]; dist=p["obd"] if a=="obd" else p["ego_c"][:,1] if a=="cam" else p["can"]
    if a=="obd": dist=np.where(dist>0,dist+.5/3.6*p["dt"],0)  # undo the rounding down, on average
    dist=np.where(dist<.02,0,dist); yaw=cam[:,0] if b=="cam" else fuse(p,cam,dist) if b=="fus" else fuse(p,cam*np.array([1,1,0,1,1]),dist)
    return dist,yaw
M=None
def prepall(names,procs=14):
    J=[(n,x) for n in names for x in "sc" if not os.path.exists(f"{S}/ego/{n}_{x}.npy")]
    with mp.get_context("fork").Pool(procs) as P: P.starmap(prep,J,chunksize=1); P.map(prep,names,chunksize=1)
def doubt(p,mode,yaw):
    """1 sigma turn error per step: the camera is least sure in sharp turns and when few points agree"""
    q=p["ego_c" if mode.startswith("cam") else "ego_s"][:,2]
    return np.where(yaw==0,0,np.abs(yaw)*.12+np.radians(.25)*np.clip(.75-q,0,1)) if mode.endswith("+cam") else np.abs(yaw)*.01
def one(a):
    n,mode,seed,kw=a; p=prep(n); dist,yaw=inputs(p,mode); g=np.random.default_rng(100+seed)
    if mode.startswith("cam"): dist=dist*(1.31 if "rav4" in n else 1.165)*(1+.03*g.normal())  # camera height measured once, 3% error
    g=np.random.default_rng(100+seed); th=np.radians(5)*g.normal(); s=p["truth"][0]+g.normal(0,7,2)
    if mode.startswith("cam"): kw={**dict(sscale=.05,rw_scale=.003),**kw}
    kw=dict(kw); ds=kw.pop('doubt',0.); kw={**(dict(tgain=.12) if mode.endswith('+cam') else {}),**kw}; r=mapf.run(M,s,p["head"][0]+th,dist,yaw,seed=seed,yaw_sig=ds*doubt(p,mode,yaw),**kw); e=np.linalg.norm(r[:,:2]-p["truth"],axis=1); return n,mode,seed,mapf.score(e),e,r
def main(names,modes,seeds,kw,procs=12,quiet=False):
    global M; mk={k:kw.pop(k) for k in list(kw) if k in("sp","sa","keep_right")}; M=mapf.Map(*roads.load(S+"/osm/sf.json"),**mk)
    prepall(names)
    with mp.get_context("fork").Pool(procs) as P:
        R=P.map(one,[(n,m,s,dict(kw)) for n in names for m in modes for s in range(seeds)],chunksize=1)
    return R
def table(R,modes,names):
    for m in modes:
        A=[]
        for n in names:
            X=np.array([r[3] for r in R if r[0]==n and r[1]==m]); A.append(X); print(f"  {m:9s} {n:14s} median {np.median(X[:,0]):6.1f} p95 {np.median(X[:,1]):6.1f} max {np.median(X[:,2]):6.0f} (worst seed {X[:,2].max():5.0f}) <10m {X[:,3].mean():3.0f}% <25m {X[:,4].mean():3.0f}%")
        A=np.concatenate(A); print(f"  {m:9s} ALL            median {np.median(A[:,0]):6.1f} p95 {np.median(A[:,1]):6.1f} max {np.median(A[:,2]):6.0f} (worst {A[:,2].max():5.0f}) <10m {A[:,3].mean():3.0f}% <25m {A[:,4].mean():3.0f}%")
if __name__=="__main__":
    t=time.time(); w=sys.argv[1]; names=list(dict(DEV=sets.DEV,HELD=sets.HELD).get(w) or w.split(",")); modes=sys.argv[2].split(","); kw={k:float(v) for k,v in(x.split("=") for x in sys.argv[4:])}
    if "n" in kw: kw["n"]=int(kw["n"])
    R=main(names,modes,int(sys.argv[3]),kw); table(R,modes,names); print("%.0f s"%(time.time()-t))
