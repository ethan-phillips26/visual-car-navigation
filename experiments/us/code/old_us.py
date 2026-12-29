"""The project's original vo.py + match.py logic, unchanged in method, run on the US drives (half-size images) as a baseline."""
import sys,os,time,json,numpy as np,multiprocessing as mp
import sets,data,ev
from scipy.spatial import cKDTree
S=ev.S; H0=1.2; RD=np.radians
def vo(a):
    n,k,d=a; out=f"{S}/old/{n}_{k:03d}.npy"
    if os.path.exists(out): return
    import cv2,av; cv2.setNumThreads(1); cv2.setRNGSeed(0); K=np.array([[455.,0,290.75],[0,455.,218.25],[0,0,1]]); ws=.5; R=[]; rec=None; scales=[]; ld=ly=0.
    with av.open(d+"/video.hevc") as c:
        for i,fr in enumerate(c.decode(video=0)):
            if i%2: continue
            cur=cv2.resize(fr.to_ndarray(format="gray"),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
            if rec is None: rec=cur; continue
            yaw,dist=ly,ld; p0=cv2.goodFeaturesToTrack(rec,1500,.01,8*ws)
            if p0 is not None:
                p1,ok,_=cv2.calcOpticalFlowPyrLK(rec,cur,p0,None,winSize=(21,21),maxLevel=3); b,ok2,_=cv2.calcOpticalFlowPyrLK(cur,rec,p1,None,winSize=(21,21),maxLevel=3)
                g=(ok.ravel()==1)&(ok2.ravel()==1)&(np.linalg.norm((p0-b).reshape(-1,2),axis=1)<1); q0,q1=p0[g].reshape(-1,2),p1[g].reshape(-1,2)
                if len(q0)>=20:
                    if np.median(np.linalg.norm(q1-q0,axis=1))<1*ws: yaw,dist=0.,0.
                    else:
                        E,m=cv2.findEssentialMat(q0,q1,K,cv2.RANSAC,.999,1.)
                        if E is not None and E.shape==(3,3):
                            _,Ro,tr,m=cv2.recoverPose(E,q0,q1,K,mask=m); rel=Ro.T; yaw=-np.arctan2(rel[0,2],rel[2,2]); yaw=0. if abs(yaw)>RD(6) else yaw
                            inl=m.ravel()>0; roi=inl&(q0[:,1]>K[1,2]+30*ws)&(np.abs(q0[:,0]-K[0,2])<.3*cur.shape[1])
                            if roi.sum()>=8:
                                X=cv2.triangulatePoints(K@np.eye(3,4),K@np.hstack([Ro,tr]),q0[roi].T,q1[roi].T); X=(X[:3]/X[3]).T; h=X[(X[:,2]>0)&(X[:,1]>0),1]
                                if len(h)>=8: scales.append(H0/np.median(h))
                            if scales: dist=float(np.clip(np.median(scales[-5:]),0,4))
            R.append((i-2,yaw,dist)); ld,ly=dist,yaw; rec=cur
    np.save(out,np.array(R))
def pf(T,start,h0,dist,turns,seed,spread,n=3000):
    tree,ang=T; rng=np.random.default_rng(seed); pos=start+rng.normal(0,10,(n,2)); head=h0+rng.normal(0,RD(5),n); scale=rng.normal(1,spread,n); logw=np.zeros(n); est=[]; since=0.
    for dy,ds in zip(turns,dist):
        if ds>0:
            root=np.sqrt(ds); head+=dy+rng.normal(0,RD(.35)*root,n); scale=np.clip(scale+rng.normal(0,.006*root,n),.6,1.6); st=ds*scale; pos+=np.column_stack([st*np.cos(head),st*np.sin(head)])+rng.normal(0,.15*root,(n,2)); since+=ds
        if since>=3.:
            since=0.; dd,i=tree.query(pos); off=np.angle(np.exp(2j*(head-ang[i])))/2; logw+=.5*np.log(np.exp(-.5*(dd/6)**2)*np.exp(-.5*(off/RD(15))**2)+.02); logw-=logw.max()
        w=np.exp(logw); w/=w.sum(); best=pos[w.argmax()]; near=np.linalg.norm(pos-best,axis=1)<30; est.append(np.average(pos[near],axis=0,weights=w[near]+1e-300))
        if 1/np.sum(w*w)<n/2: idx=np.searchsorted(np.cumsum(w),(rng.random()+np.arange(n))/n).clip(0,n-1); pos,head,scale,logw=pos[idx].copy(),head[idx].copy(),scale[idx].copy(),np.zeros(n)
    return np.array(est)
def score(a):
    n,mode,seed=a; p=ev.prep(n); D=data.build(*{**sets.DEV,**sets.HELD}[n]); fr=np.r_[0,np.cumsum(D["frames"])]; import mapf,glob
    R=np.concatenate([np.load(f)+[fr[k],0,0] for k,f in enumerate(sorted(glob.glob(f"{S}/old/{n}_*.npy")))]); t=D["t"][np.minimum(R[:,0].astype(int)+2,len(D["t"])-1)]; j=np.clip(np.searchsorted(t,p["t"]-.01),0,len(t)-1)
    yaw,dc=R[j,1],R[j,2]; dist=p["obd"] if mode=="obd" else dc; yaw=np.where(dist<.05,0,yaw) if mode=="obd" else yaw; g=np.random.default_rng(100+seed); th=RD(5)*g.normal(); s=p["truth"][0]+g.normal(0,7,2)
    r=pf(MT,s,p["head"][0]+th,dist,yaw,seed,.02 if mode=="obd" else .15); e=np.linalg.norm(r-p["truth"],axis=1); return n,mode,seed,mapf.score(e),e
if __name__=="__main__":
    what,names=sys.argv[1],list(getattr(sets,sys.argv[2])); al={**sets.DEV,**sets.HELD}; ctx=mp.get_context("fork")
    if what=="vo":
        J=[(n,k,d) for n in names for k,d in enumerate(data.segdirs(*al[n]))]; t=time.time()
        with ctx.Pool(int(sys.argv[3])) as P: P.map(vo,J,chunksize=1)
        print(len(J),"parts %.0f s"%(time.time()-t))
    else:
        import roads; P_,A_,_,_=roads.load(S+"/osm/sf.json"); MT=(cKDTree(P_),A_)
        with ctx.Pool(18) as P: R=P.map(score,[(n,m,s) for n in names for m in("obd","cam") for s in range(3)],chunksize=1)
        ev.table(R,["obd","cam"],names)
