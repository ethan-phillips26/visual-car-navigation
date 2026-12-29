"""Build one aligned 20 Hz record per drive: truth pose, CAN speed, gyro, accel."""
import json,os,sys,numpy as np
S=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,S+"/code"); import sets
LAT0,LON0=37.65,-122.44; KX=111320*np.cos(np.radians(LAT0)); KY=110990.
def ld(p):
    if open(p,'rb').read(6)!=b'\x93NUMPY': raise ValueError(p)
    return np.load(p,allow_pickle=False)
def geo(e):
    x,y,z=e.T; a=6378137.;f=1/298.257223563;b=a*(1-f);e2=f*(2-f);ep=e2/(1-e2);p=np.hypot(x,y);t=np.arctan2(z*a,p*b)
    la=np.arctan2(z+ep*b*np.sin(t)**3,p-e2*a*np.cos(t)**3); return np.degrees(la),np.degrees(np.arctan2(y,x)),p/np.cos(la)-a/np.sqrt(1-e2*np.sin(la)**2)
def xy(la,lo): return np.column_stack([(np.asarray(lo)-LON0)*KX,(np.asarray(la)-LAT0)*KY])
def segdirs(c,rt,a,b): return [f"{S}/c2k/Chunk_{c}/{rt}/{s}" for s in range(a,b+1)]
def build(c,rt,a,b):
    g={k:[] for k in("t","p","v","ct","cv","wt","wv","gt","gv","at","av","st","sv")}
    frames=[]
    for d in segdirs(c,rt,a,b):
        G=d+"/global_pose/";L=d+"/processed_log/"
        t=ld(G+"frame_times"); g["t"].append(t); g["p"].append(ld(G+"frame_positions")); g["v"].append(ld(G+"frame_velocities")); frames.append(len(t))
        for k,q in(("c","CAN/speed"),("w","CAN/wheel_speed"),("g","IMU/gyro_uncalibrated"),("a","IMU/accelerometer"),("s","CAN/steering_angle")):
            try: x,y=ld(f"{L}{q}/t"),ld(f"{L}{q}/value")
            except (OSError,ValueError): continue
            if k=="g" and len(x)<100: continue
            g[k+"t"].append(x);g[k+"v"].append(y.reshape(len(x),-1))
    g={k:np.concatenate(v) if v else None for k,v in g.items()}
    la,lo,al=geo(g["p"]); P=xy(la,lo); sl,cl=np.sin(np.radians(la)),np.cos(np.radians(la)); so,co=np.sin(np.radians(lo)),np.cos(np.radians(lo)); V=g["v"]
    E=-so*V[:,0]+co*V[:,1]; N=-sl*co*V[:,0]-sl*so*V[:,1]+cl*V[:,2]; sp=np.hypot(E,N)
    m=sp>1.5; h=np.interp(g["t"],g["t"][m],np.unwrap(np.arctan2(N,E)[m]))
    t=g["t"]; ip=lambda a,b:(lambda o:np.interp(t,a[o],b[o]))(np.argsort(a))
    Q=np.concatenate([ld(x+"/global_pose/frame_orientations") for x in segdirs(c,rt,a,b)]); w,x,y,z=Q.T  # columns of R(ecef<-device): forward axis
    fw=np.column_stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)]); fE=-so*fw[:,0]+co*fw[:,1]; fN=-sl*co*fw[:,0]-sl*so*fw[:,1]+cl*fw[:,2]; yo=np.unwrap(np.arctan2(fN,fE))
    off=np.angle(np.mean(np.exp(1j*(np.arctan2(N,E)-yo))[sp>8])); h2=yo+off
    out=dict(travel=h,t=t,frames=np.array(frames),truth=P,alt=al,head=h2,vtrue=sp,speed=ip(g["ct"],g["cv"][:,0]))
    if g["gv"] is not None: out["gyro"]=np.column_stack([ip(g["gt"],g["gv"][:,i]) for i in range(3)]); out["gyro_n"]=len(g["gt"])/(t[-1]-t[0])
    if g["av"] is not None: out["acc"]=np.column_stack([ip(g["at"],g["av"][:,i]) for i in range(3)])
    if g["wv"] is not None: out["wheel"]=np.column_stack([ip(g["wt"],g["wv"][:,i]) for i in range(g["wv"].shape[1])])
    return out
if __name__=="__main__":
    for n,r in {**sets.DEV}.items():
        d=build(*r); dt=np.diff(d["t"],prepend=d["t"][0]-.05); v=d["vtrue"]; m=v>5
        s=f"{n:14s} {len(dt)} fr  CAN/true dist {np.sum(d['speed']*dt)/np.sum(v*dt):.4f} truth-path/vel {np.linalg.norm(np.diff(d['truth'],axis=0),axis=1).sum()/np.sum(v*dt):.4f}"
        if "gyro" in d:
            hr=np.gradient(d["head"],d["t"]); w=d["gyro"]; k=np.ones(20)/20; f=lambda x:np.convolve(x,k,"same")
            A=np.column_stack([w,np.ones(len(w))])[m]; c,*_=np.linalg.lstsq(A,f(hr)[m],rcond=None); res=f(hr)[m]-f(A@c)
            still=d["speed"]<.05; yaw=w@c[:3]; 
            e=np.cumsum((yaw+c[3]-np.gradient(d["head"],d["t"]))*dt)
            s+=f" gyro {d['gyro_n']:.0f}Hz fit {np.round(c,3)} rms {np.degrees(res.std()):.2f} deg/s; still bias {np.degrees(np.median(yaw[still])) if still.any() else np.nan:.3f} std; drift end {np.degrees(e[-1]):.1f} max {np.degrees(np.abs(e).max()):.1f} deg"
        print(s)
