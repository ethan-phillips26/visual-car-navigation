"""Car ego-motion from tracks: yaw per 0.1 s pair and distance in camera heights. Causal; learns the camera's pointing direction as it goes."""
import sys,os,glob,numpy as np
S=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,S+"/code")
def rot(w):
    a=np.linalg.norm(w); K=np.array([[0,-w[2],w[1]],[w[2],0,-w[0]],[-w[1],w[0],0]])
    return np.eye(3)+K if a<1e-9 else np.eye(3)+np.sin(a)/a*K+(1-np.cos(a))/a**2*K@K
GRID=np.arange(.04,3.6,.02)
class Ego:
    def __init__(s,f,cx,cy,lever=1.,height=1.35,seed=0,pen=0.,cont=.02,sig=.35,slipn=.25,cap=.14,fs=.0007,fw=.05,jerk=.012,stat=.35,kup=6,kdn=50,qs=.025,low=.6):
        s.pen,s.cont,s.sig,s.slipn,s.cap=pen,cont,sig,slipn,cap; s.fs,s.fw=fs,fw; s.qs,s.low,s.jerk,s.stat=qs,low,jerk,stat
        s.f,s.c=f,np.array([cx,cy]); s.lever,s.h=lever,height; s.rng=np.random.default_rng(seed)
        s.foe=np.zeros(2); s.P=np.full(2,.05**2); s.w=np.zeros(3); s.s=0.; s.n=0; s.buf=[]; s.Ps=1.; s.hi=s.lo=0; s.kup,s.kdn=kup,kdn
    def far(s,q):
        """Turn from points above the horizon: mostly distant, so they shift sideways only when the car turns. Returns yaw, sigma."""
        x=(q[:,0]-s.c[0])/s.f; y=(q[:,1]-s.c[1])/s.f-s.foe[1]; u=y<-.03
        if u.sum()<6: return 0.,np.inf
        x=x[u]; fx=(q[u,2]-q[u,0])/s.f; a=1+x*x; w=np.median(fx/a); k=0.
        for _ in range(4):  # flow = turn*(1+x^2) + growth*x
            r=fx-w*a-k*(x-s.foe[0]); sc=max(1.48*np.median(np.abs(r)),.3/s.f); W=1/(1+(r/sc)**2)**2; A=np.column_stack([a,x-s.foe[0]]); Q=(A*W[:,None]).T@A+np.diag([1e-9,.05]); w,k=np.linalg.solve(Q,(A*W[:,None]).T@fx)
        return w,max(sc*2.5/np.sqrt(W.sum()),s.fs)+.04*abs(w)
    def step(s,q,dist=None):
        """q: Nx4 pixels. dist: metres from the car's speed if known. Returns yaw, distance/height, quality"""
        N=len(q)
        fl=np.abs(q[:,2:]-q[:,:2]).max(1)
        if dist is not None and dist<.01 or dist is None and N>=8 and np.percentile(fl,65)<.3:
            s.s=0.; s.w[:]=0; s.buf=[]; s.Ps=.1**2; s.hi=s.lo=0; w,sd=s.far(q)  # may still be creeping round a corner
            u=(q[:,1]-s.c[1])/s.f<s.foe[1]-.03
            if u.sum()>=15 and abs(w)>.0015 and sd<.25*abs(w) and np.percentile(fl[u],25)>.4*s.f*abs(w): s.w[1]=w; return w,0.,.5
            return 0.,0.,1.
        if N<25: s.w*=.8; return s.w[1],s.s,0.
        if (dist is None or dist>.2) and np.percentile(fl,85)>1.:  # leftovers fixed to the car or glass
            k=(fl>max(.3,s.stat*s.f*abs(s.w[1])))|(np.hypot(*(q[:,:2]-s.c-s.f*s.foe).T)<.2*s.f)&(abs(s.w[1])<.006); q=q[k]; N=len(q)
            if N<25: s.w*=.8; return s.w[1],s.s,0.
        wf,sf=s.far(q)
        f0=np.column_stack([(q[:,:2]-s.c)/s.f,np.ones(N)]); f1=np.column_stack([(q[:,2:]-s.c)/s.f,np.ones(N)])
        d=dist if dist is not None else max(s.s*s.h,.05); slip=s.lever/max(d,.15)
        def lin(w,t):
            g=f0@rot(w).T; e=np.cross(f1,t); l=np.cross(t,g); nn=np.hypot(l[:,0],l[:,1])+2e-3
            return np.cross(g,e)/nn[:,None],(e*g).sum(1)/nn,g,l/nn[:,None]
        t0=np.array([s.foe[0]-min(slip*s.w[1],.4) if abs(s.w[1])>.002 else s.foe[0],s.foe[1],1.])
        A,b,_,_=lin(s.w,t0); k=s.rng.integers(0,N,(120,3)); M=A[k]; de=np.abs(np.linalg.det(M)); ok=de>1e-7
        H=np.linalg.solve(M[ok],-b[k][ok][:,:,None])[:,:,0] if ok.any() else np.zeros((0,3))
        H=np.vstack([np.zeros(3),H[np.abs(H).max(1)<.08]])
        if np.isfinite(sf): H=np.vstack([H,[0,wf-s.w[1],0]])
        th=1./s.f
        r=np.abs(H@A.T+b); cost=np.minimum(r/th,1.).sum(1)+N*(s.pen*np.abs(H[:,1]+s.w[1])/.02+s.cont*np.minimum((H[:,1]/s.jerk)**2,12)+(s.fw*np.minimum(((H[:,1]+s.w[1]-wf)/sf)**2,9) if np.isfinite(sf) else 0))
        w=s.w+H[cost.argmin()]; t=t0.copy(); sg=s.sig/s.f
        for it in range(6):
            tp=np.array([s.foe[0]-np.clip(slip*w[1],-.4,.4),s.foe[1]])
            A,b,g,l=lin(w,t); T=np.cross(g,f1)  # d r/d t = t.(g x f1)
            nn=1/np.maximum(np.abs(l).max(1),1e-9); L=np.cross(t,g); T=T[:,:2]/(np.hypot(L[:,0],L[:,1])+2e-3)[:,None]
            J=np.column_stack([A,T]); W=1/(1+(b/sg)**2)**(1 if it<3 else 2)
            pr=1/(s.P+.006**2+(s.slipn*slip*w[1])**2*np.array([1,.05])); Q=(J*(W/sg**2)[:,None]).T@J; v=-(J*(W/sg**2)[:,None]).T@b
            Q[3:,3:]+=np.diag(pr); v[3:]+=pr*(tp-t[:2]); Q[:3,:3]+=np.eye(3)*1e2
            if np.isfinite(sf): z=wf-w[1]; g_=1/sf**2/(1+(z/sf/3)**2); Q[1,1]+=g_; v[1]+=g_*z
            x=np.linalg.solve(Q,v); w=w+x[:3]; t[:2]+=x[3:]
            if np.abs(x).max()<1e-6: break
        inl=np.abs(b)<2*sg; ql=inl.mean()
        if abs(w[1])>s.cap or inl.sum()<15: s.w*=.8; return s.w[1],s.s,0.
        # learn where the camera points: only when driving straight and fast enough
        C=np.linalg.inv(Q)
        if abs(w[1])<.004 and d>.5 and ql>.3:
            s.n+=1; K=np.maximum(s.P/(s.P+np.diag(C)[3:]+.01**2),1/1500); inn=np.clip(t[:2]-s.foe,-.03,.03); s.foe+=K*inn; s.P=np.maximum((1-K)*s.P,1e-7)
        s.w=w
        # road plane: 1/y0-1/y1 is distance/height for road points, in a frame looking along the motion
        a=np.array([s.foe[0],s.foe[1],1.]); a/=np.linalg.norm(a); R=rot(np.array([a[1],-a[0],0.]))  # a -> z
        G=(f0@rot(w).T)@R.T; F=f1@R.T; G=G[:,:2]/G[:,2:]; F=F[:,:2]/F[:,2:]
        m=(G[:,1]>.07)&(F[:,1]>.07)&(np.abs(G[:,0]/G[:,1])<2.2)&(np.abs(b)<3*sg)
        y0,y1=G[m,1],F[m,1]; z=1/y0-1/y1; sd=.5/s.f*1.4/(y0*y1)+.03*np.abs(z)+2e-3
        s.buf.append((z,sd)); s.buf=s.buf[-10:]; s.Ps+=s.qs**2  # speed cannot jump: about 0.35 g, 1 sigma
        Z=np.concatenate([x[0] for x in s.buf]); D=np.concatenate([x[1] for x in s.buf])+.01
        if len(Z)>=12:
            # road speed = the best supported moving cluster over the last second; fixed-to-car and lead-car points sit at zero
            u=Z>.03; V=np.exp(-.5*((GRID[:,None]-Z[u])/D[u])**2).sum(1); V*=.35+.65*np.exp(-.5*((GRID-s.s)/(.08+.12*s.s+np.sqrt(s.Ps)))**2) if s.s>0 else 1.
            j=V.argmax(); ok=V[j]>4
            # Fixed scenery never looks slower than the road; only traffic going our way does. So jump up readily, down reluctantly.
            up=np.exp(-.5*((GRID[:,None]-Z[u])/D[u])**2).sum(1)*(GRID>s.s+.25+.2*s.s); i=up.argmax(); here=np.exp(-.5*((s.s-Z[u])/D[u])**2).sum()
            s.hi=s.hi+1 if s.s>0 and up[i]>5 and up[i]>.6*here else max(s.hi-2,0); s.lo=s.lo+1 if s.s>0 and ok and here<2 and GRID[j]<.7*s.s else max(s.lo-1,0)
            if ok and s.s==0: s.s=GRID[j]; s.Ps=.1**2
            elif s.hi>s.kup: s.s=GRID[i]; s.Ps=.1**2; s.hi=s.lo=0
            elif s.lo>s.kdn: s.s=GRID[j]; s.Ps=.1**2; s.hi=s.lo=0
        if len(z) and s.s>0:
            W=1/sd**2; g=np.exp(-.5*((z-s.s)**2/(sd**2+s.Ps+.02**2)))
            if s.s>.12: g*=z>s.low*s.s
            W=W*g**.5*(g>.05); I=W.sum()*.5
            if I>0: z0=(W*z).sum()/W.sum(); K=s.Ps/(s.Ps+1/I+.01**2); s.s=max(s.s+K*(z0-s.s),0.); s.Ps*=1-K
        s.Ps=min(s.Ps,.3**2)
        return w[1],s.s,ql
def load(name):
    T=[np.load(f) for f in sorted(glob.glob(f"{S}/tracks/{name}_*.npz"))]; n=np.concatenate([x["n"] for x in T]); q=np.concatenate([x["q"] for x in T]); i=[];o=0
    return n,q,T
def run(name,cam,dist=None,**k):
    n,q,_=load(name); e=Ego(*cam,**k); o=np.r_[0,np.cumsum(n)]
    r=np.array([(*e.step(q[o[i]:o[i+1]].astype(float),None if dist is None else dist[i]),*e.foe) for i in range(len(n))])
    return r
def kitti(name):
    D=os.environ.get("KITTI_DIR",os.path.expanduser("~/visualcarnav-data/kitti")); K=D+"/2011_09_30"; v=dict(np.load(f"{D}/vo_{name}.npz"))
    P=[np.array(l.split()[1:],float) for l in open(K+"/calib_cam_to_cam.txt") if l.startswith("P_rect_00")][0]
    return (P[0]/2,P[2]/2,P[6]/2),v
def kjob(a):
    n,mode=a; import time; cam,v=kitti(n); t=time.time(); r=run("k"+n,cam,v["dist_speed"][1:] if mode else None,height=1.65); ms=1e3*(time.time()-t)/len(r)
    tr=np.diff(np.unwrap(v["gps_yaw"])); return n,mode,r,tr,v,ms
if __name__=="__main__":
    import multiprocessing as mp
    with mp.get_context("fork").Pool(8) as p: out=p.map(kjob,[(n,m) for n in("0027","0034","0018","0033") for m in(1,0)])
    deg=np.degrees
    for n,m,r,tr,v,ms in out:
        e=np.cumsum(r[:,0]-tr); o=np.cumsum(v["dyaw"][1:]-tr); D=v["dist_speed"][1:].sum()
        print(n,"with speed" if m else "camera only","| yaw drift end/max: new %.1f/%.1f old %.1f/%.1f deg | per-frame rms new %.3f old %.3f | dist ratio new %.2f old %.2f | foe %s | %.1f ms"%(deg(e[-1]),deg(abs(e).max()),deg(o[-1]),deg(abs(o).max()),deg((r[:,0]-tr).std()),deg((v["dyaw"][1:]-tr).std()),r[:,1].sum()*1.65/D,v["dist_cam"].sum()/D,np.round(r[-1,3:],4),ms))
