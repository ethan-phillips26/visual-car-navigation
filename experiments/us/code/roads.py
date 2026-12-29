import json,numpy as np,data
def load(f,step=2.0):
    P,A,O,W=[],[],[],[]
    for w in json.load(open(f))["elements"]:
        t=w["tags"]; k=t["highway"]; ow=t.get("oneway")
        one=1 if ow in("yes","1","true") or k.startswith("motorway") and ow!="no" or t.get("junction")=="roundabout" else -1 if ow=="-1" else 0
        g=data.xy([n["lat"] for n in w["geometry"]],[n["lon"] for n in w["geometry"]])
        if one==-1: g=g[::-1]; one=1
        try: lanes=float(t.get("lanes",0))
        except ValueError: lanes=0
        lanes=lanes or (3 if k=="motorway" else 2 if not one else 1)
        for s,e in zip(g[:-1],g[1:]):
            L=np.linalg.norm(e-s); n=max(int(L/step),1); f=np.linspace(0,1,n+1)[:,None]
            P.append(s+(e-s)*f); A.append(np.full(n+1,np.arctan2(*(e-s)[::-1]))); O.append(np.full(n+1,one)); W.append(np.column_stack([np.full(n+1,k=="service"),np.full(n+1,lanes)]))
    return np.concatenate(P),np.concatenate(A),np.concatenate(O),np.concatenate(W)
if __name__=="__main__":
    import sys; from scipy.spatial import cKDTree; import sets
    P,A,O,W=load(sys.argv[1]); T=cKDTree(P); print(len(P),"map points")
    for n,(c,r,a,b) in sets.DEV.items():
        p=[]; h=[]
        for d in data.segdirs(c,r,a,b):
            la,lo,_=data.geo(data.ld(d+"/global_pose/frame_positions")); p.append(data.xy(la,lo)[::20])
        p=np.concatenate(p); q=np.gradient(p,axis=0); m=np.linalg.norm(q,axis=1)>2; p=p[m];h=np.arctan2(q[m,1],q[m,0])
        dd,i=T.query(p,k=60); off=np.abs(np.angle(np.exp(1j*(h[:,None]-A[i])))); off=np.where(O[i]==0,np.minimum(off,np.pi-off),off)
        dd=np.where(off<np.radians(20),dd,99).min(1); print(n,"true track to nearest aligned road centre: median %.1f p90 %.1f p99 %.1f m"%tuple(np.percentile(dd,[50,90,99])))
