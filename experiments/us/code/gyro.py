import sys,os,numpy as np; S=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,S+"/code"); import data,sets
def quat_yaw(c,r,a,b):
    # yaw rate from the reference orientation (about the car's own down axis)
    q=np.concatenate([data.ld(d+"/global_pose/frame_orientations") for d in data.segdirs(c,r,a,b)]); w,v=q[:,0],q[:,1:]
    a0,b0=q[:-1],q[1:]; vv=a0[:,:1]*b0[:,1:]-b0[:,:1]*a0[:,1:]-np.cross(a0[:,1:],b0[:,1:]); ww=(a0*b0).sum(1); return np.vstack([np.zeros(3),2*vv*np.sign(ww)[:,None]])*20
if __name__=="__main__":
  for n,r in sets.DEV.items():
    d=data.build(*r); t=d["t"]; dt=np.diff(t,prepend=t[0]-.05); k=np.ones(10)/10; f=lambda x:np.convolve(x,k,"same"); m=d["vtrue"]>5
    hr=f(np.gradient(d["head"],t)); qr=quat_yaw(*r); out=[]
    for name,ref in(("track",hr),("orient",f(qr[:,2]))):
        best=(9,)
        for lag in np.arange(-1.,1.01,.05):
            g=np.interp(t+lag,t,f(d["gyro"][:,2])); c=np.polyfit(g[m],ref[m],1); e=(ref[m]-np.polyval(c,g[m])).std()
            if e<best[0]: best=(e,lag,c)
        out.append(f"{name}: lag {best[1]:+.2f}s gain {best[2][0]:.3f} bias {np.degrees(best[2][1]):+.2f} rms {np.degrees(best[0]):.2f} deg/s")
    st=d["speed"]<.05; g=np.degrees(d["gyro"][:,2]); i=np.flatnonzero(np.diff(np.r_[0,st.astype(int),0])); B=[np.median(g[a+5:b-5]) for a,b in zip(i[::2],i[1::2]) if b-a>40]
    print(n,"|"," | ".join(out),"| bias at stops",np.round(B,2),"noise %.2f"%np.median([g[a+5:b-5].std() for a,b in zip(i[::2],i[1::2]) if b-a>40]))
