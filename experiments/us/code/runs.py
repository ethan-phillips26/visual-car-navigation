import multiprocessing as mp,sys,json,os,glob,collections,numpy as np
from concurrent.futures import ProcessPoolExecutor
S=sys.argv[1]
def ld(p): return np.load(p,allow_pickle=False) if open(p,'rb').read(6)==b'\x93NUMPY' else None
def geo(e):
    x,y,z=e.T; a=6378137.;f=1/298.257223563;b=a*(1-f);e2=f*(2-f);ep=e2/(1-e2);p=np.hypot(x,y);t=np.arctan2(z*a,p*b)
    la=np.arctan2(z+ep*b*np.sin(t)**3,p-e2*a*np.cos(t)**3); return np.degrees(la),np.degrees(np.arctan2(y,x))
def one(rt):
    out=[]; cur=None
    segs=sorted(int(s) for s in os.listdir(rt) if s.isdigit())
    def close(c):
        if c is None or len(c['s'])<4: return
        T=np.concatenate(c['t']);P=np.concatenate(c['p']);V=np.concatenate(c['v']); la,lo=geo(P)
        cl,sl=np.cos(np.radians(la[0])),np.sin(np.radians(la[0])); co,so=np.cos(np.radians(lo[0])),np.sin(np.radians(lo[0]))
        E=-so*V[:,0]+co*V[:,1]; N=-sl*co*V[:,0]-sl*so*V[:,1]+cl*V[:,2]; sp=np.hypot(E,N)
        m=sp>2; h=np.unwrap(np.arctan2(N,E)[m]); h=h[::20]; w=15
        d=h[w:]-h[:-w] if len(h)>w else np.zeros(1); turns=0;i=0
        while i<len(d):
            if abs(d[i])>np.radians(60): turns+=1;i+=w
            else: i+=1
        dt=np.diff(T); out.append(dict(route=c['r'],chunk=c['c'],s0=c['s'][0],s1=c['s'][-1],n=len(c['s']),km=round(float((sp[1:]*dt).sum()/1000),1),turns=turns,slow=round(float((sp<15).mean()),2),stop=round(float((sp<.3).mean()),2),maxgap=round(float(dt.max()),2),lat=[round(la.min(),3),round(la.max(),3)],lon=[round(lo.min(),3),round(lo.max(),3)]))
    for s in segs:
        g=f"{rt}/{s}/global_pose/"
        try: t,p,v=(ld(g+k) for k in("frame_times","frame_positions","frame_velocities"))
        except OSError: t=None
        if t is None or not np.isfinite(p).all(): close(cur);cur=None;continue
        if cur and s==cur['s'][-1]+1 and t[0]-cur['t'][-1][-1]<0.5:
            for k,x in zip('stpv',(s,t,p,v)): cur[k].append(x)
        else: close(cur);cur=dict(r=rt.split('/')[-1],c=int(rt.split('/')[-2].split('_')[1]),s=[s],t=[t],p=[p],v=[v])
    close(cur); return out
if __name__!="__main__": raise SystemExit
R=[x for l in ProcessPoolExecutor(10,mp_context=mp.get_context("fork")).map(one,glob.glob(S+"/c2k/Chunk_*/*")) for x in l]
json.dump(R,open(S+"/idx/runs.json","w"))
def show(x): print(x['chunk'],x['route'][:4]+x['route'][16:],f"{x['s0']}-{x['s1']}",x['n'],"min",x['km'],"km turns",x['turns'],"slow",x['slow'],"stop",x['stop'],"gap",x['maxgap'],x['lat'],x['lon'])
print(len(R)); print("LONGEST")
for x in sorted(R,key=lambda x:-x['n'])[:22]: show(x)
print("MOST TURNS")
for x in sorted(R,key=lambda x:-x['turns']/x['n']**.3)[:26]: show(x)
