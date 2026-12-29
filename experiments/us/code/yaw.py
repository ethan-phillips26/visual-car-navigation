import sys,numpy as np,ev,multiprocessing as mp,sets
def f(n):
    p=ev.prep(n); tr=np.diff(p["head"],prepend=p["head"][0]); D=p["obd"]; o=[]
    v=p["vtrue"]; m=v>3; dg=np.degrees
    for nm,y in(("cam",np.where(D>0,p["ego_s"][:,0],0)),("fused",ev.inputs(p,"obd+fus")[1]),("gyro",ev.inputs(p,"obd+gyro")[1])):
        e=np.cumsum(y-tr); W=600; seg=np.array([e[i+W]-e[i] for i in range(0,len(e)-W,W)]); o.append(f"{nm}: drift/min rms {dg(np.sqrt((seg**2).mean())):.1f} max {dg(abs(e).max()):.0f}")
    r=p["ego_c"][:,1]; T=v*p["dt"]; h=[T[i:i+600].sum()/max(r[i:i+600].sum(),1e-3) for i in range(0,len(T)-600,600)]
    return n,o,np.round(h,2),np.round(p["ego_s"][-1,3:],3),T.sum()/r.sum()
if __name__=="__main__":
    with mp.get_context("fork").Pool(8) as P:
        for n,o,h,fo,k in P.map(f,sys.argv[1].split(",")): print(n," | ".join(o),"| implied cam height per min",h,"overall %.2f"%k,"foe",fo)
