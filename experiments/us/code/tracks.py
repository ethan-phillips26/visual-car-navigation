"""Point tracks between frames 0.1 s apart, half-size images. usage: tracks.py SET|drive[,drive] [workers]; kitti:0018 for KITTI."""
import sys,os,glob,time,numpy as np,multiprocessing as mp
S=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,S+"/code"); import sets,data
class Tracker:
    """Learns which image cells never move while the car does (hood, dashboard, reflections, dirt) and skips them."""
    C=18
    def __init__(s,cv2,shape): s.cv2=cv2; s.g=np.zeros((shape[0]//s.C+1,shape[1]//s.C+1),np.float32); s.shape=shape
    def mask(s):
        m=(s.g<3).astype(np.uint8)*255; h,w=s.shape
        return np.repeat(np.repeat(m,s.C,0),s.C,1)[:h,:w].copy()
    def detect(s,g):
        cv2=s.cv2; h,w=g.shape; M=s.mask(); r=slice(int(.54*h),int(.92*h)),slice(int(.15*w),int(.85*w))
        a=cv2.goodFeaturesToTrack(g,300,.005,9,mask=M); b=cv2.goodFeaturesToTrack(g[r],150,.01,9,mask=M[r].copy())
        L=[x.reshape(-1,2)+o for x,o in((a,(0,0)),(b,(r[1].start,r[0].start))) if x is not None]
        return np.concatenate(L).astype(np.float32) if L else np.zeros((0,2),np.float32)
    def track(s,A,B):
        cv2=s.cv2; p=s.detect(A)
        if len(p)<8: return np.zeros((0,4),np.float32)
        k=dict(winSize=(17,17),maxLevel=4,criteria=(3,20,.03))
        q,o,_=cv2.calcOpticalFlowPyrLK(A,B,p[:,None],None,**k); r,o2,_=cv2.calcOpticalFlowPyrLK(B,A,q,None,**k)
        m=(o.ravel()==1)&(o2.ravel()==1)&(np.abs(r[:,0]-p).max(1)<.5); p=p[m]; q=q[m,0]; f=np.abs(q-p).max(1)
        if len(f)>=20 and np.percentile(f,85)>2.5:  # the car is moving
            c=(p[:,1]//s.C).astype(int),(p[:,0]//s.C).astype(int); d=np.where(f<.35,1.,np.where(f>1.2,-2.,0.)); far=(np.hypot(p[:,0]-s.shape[1]/2,p[:,1]-s.shape[0]/2)>90)
            np.add.at(s.g,c,d*far); s.g*=.998; np.clip(s.g,-6,12,out=s.g)
        keep=s.g[(p[:,1]//s.C).astype(int),(p[:,0]//s.C).astype(int)]<3
        return np.column_stack([p,q])[keep]
def job(a):
    name,k,d,nxt=a; out=f"{S}/tracks/{name}_{k:03d}.npz"
    if os.path.exists(out): return 0,0
    import cv2,av; cv2.setNumThreads(1)
    def frames(f,every=2):
        with av.open(f) as c:
            for i,fr in enumerate(c.decode(video=0)):
                if i%every==0: yield i,cv2.resize(fr.to_ndarray(format="gray"),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
    T=[];I=[];prev=None;spent=0;n=0;tk=None
    def seq():
        last=0
        for i,g in frames(d+"/video.hevc"): last=i; yield i,g
        if nxt:
            for i,g in frames(nxt+"/video.hevc"): yield last+2,g; break
    for i,g in seq():
        if prev is not None:
            T0=tk or Tracker(cv2,g.shape); tk=T0; s=time.perf_counter(); t=tk.track(prev[1],g); spent+=time.perf_counter()-s; n+=1; T.append(t); I.append(prev[0])
        prev=(i,g)
    np.savez(out,n=[len(t) for t in T],i=I,q=np.concatenate(T)); return spent,n
def kitti(name):
    import cv2; cv2.setNumThreads(1); K=os.environ.get("KITTI_DIR",os.path.expanduser("~/visualcarnav-data/kitti"))+"/2011_09_30"; out=f"{S}/tracks/k{name}_000.npz"
    if os.path.exists(out): return 0,0
    T=[];prev=None;tk=None
    for f in sorted(glob.glob(f"{K}/2011_09_30_drive_{name}_sync/image_00/data/*.png")):
        g=cv2.resize(cv2.imread(f,0),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
        tk=tk or Tracker(cv2,g.shape)
        if prev is not None: T.append(tk.track(prev,g))
        prev=g
    np.savez(out,n=[len(t) for t in T],i=np.arange(len(T)),q=np.concatenate(T)); return 0,len(T)
if __name__=="__main__":
    t0=time.time(); w=sys.argv[1]
    if w=="kitti":
        with mp.get_context("fork").Pool(4) as p: r=p.map(kitti,["0018","0027","0033","0034"])
    else:
        al={**sets.DEV,**sets.HELD}; names=dict(DEV=sets.DEV,HELD=sets.HELD).get(w) or w.split(","); J=[]
        for n in names:
            D=data.segdirs(*al[n]); J+=[(n,k,d,D[k+1] if k+1<len(D) else None) for k,d in enumerate(D)]
        J=[j for j in J if os.path.exists(j[2]+"/video.hevc") and (not j[3] or os.path.exists(j[3]+"/video.hevc"))]
        with mp.get_context("fork").Pool(int(sys.argv[2])) as p: r=p.map(job,J,chunksize=1)
    s,n=map(sum,zip(*r)); print(w,len(r),"parts",n,"pairs; tracking %.1f ms/pair"%(1e3*s/max(n,1)),"wall %.0f s"%(time.time()-t0))
