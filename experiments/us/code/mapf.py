"""Road-map particle filter. State per particle: x, y, heading, distance scale, heading drift per metre."""
import numpy as np
from scipy.spatial import cKDTree
class Map:
    def __init__(s,P,A,O,W,sp=5.,sa=np.radians(8),keep_right=1.6):
        two=O==0; n=np.column_stack([np.sin(A),-np.cos(A)])  # unit vector to the right of travel
        P2=np.concatenate([P+n*(two*keep_right)[:,None],(P-n*keep_right)[two]]); A2=np.concatenate([A,A[two]+np.pi]); W2=np.concatenate([W,W[two]])
        s.sp,s.sa=sp,sa; s.half=np.where(np.concatenate([O,O[two]])==1,np.clip((W2[:,1]-1)*1.75,0,7),0.); s.svc=W2[:,0]>0; s.A=A2; s.P=P2
        s.t2=cKDTree(P2); s.k=sp/sa; s.t=cKDTree(np.column_stack([P2,s.k*np.cos(A2),s.k*np.sin(A2)]))
    def loglik(s,pos,h):
        d,i=s.t.query(np.column_stack([pos,s.k*np.cos(h),s.k*np.sin(h)]),distance_upper_bound=6*s.sp)
        bad=~np.isfinite(d); i=np.where(bad,0,i); v=pos-s.P[i]; lat=np.abs(-np.sin(s.A[i])*v[:,0]+np.cos(s.A[i])*v[:,1]); lon=np.cos(s.A[i])*v[:,0]+np.sin(s.A[i])*v[:,1]
        dh=np.angle(np.exp(1j*(h-s.A[i]))); lat=np.maximum(lat-s.half[i],0)
        L=-.5*((lat**2+np.minimum(lon**2,1e4)*(np.abs(lon)>1.5))/s.sp**2+(dh/s.sa)**2)-.7*s.svc[i]
        return np.where(bad,-60.,L)
def run(M,start,head,dist,yaw,seed=0,n=3000,scale0=1.,sscale=.02,rw_scale=.0004,yaw_n=.1,yaw_sig=None,drift=.01,pos_n=.05,every=4.,rate=.09,floor=6.,p0=10.,h0=5.,near=30.,inject=.01,ih=12.,ip=12.,reloc=.05,lostfit=-2.5,icost=3.,tgain=.01,tlen=30.):
    """dist m, yaw rad per step. yaw_n deg/sqrt(m); drift deg/m (1 sigma of constant); rate: map evidence per metre."""
    g=np.random.default_rng(seed); D=np.radians
    pos=start+g.normal(0,p0,(n,2)); h=head+g.normal(0,D(h0),n); sc=g.normal(scale0,sscale,n); b=g.normal(0,D(drift),n); lw=np.zeros(n); tg=g.normal(0,tgain,n)
    out=np.empty((len(dist),5)); ds=dy=0.; vy=0.; ph=h.copy(); est=pos.mean(0); eh=head; sd=p0; fit=0.; lost=since=0.
    for i in range(len(dist)):
        ds+=dist[i]; dy+=yaw[i]; vy+=0 if yaw_sig is None else yaw_sig[i]**2
        if dist[i]>0: a=eh+yaw[i]/2; eh+=yaw[i]; est=est+dist[i]*np.array([np.cos(a),np.sin(a)])*fsc if i and 'fsc' in locals() else est+dist[i]*np.array([np.cos(a),np.sin(a)])
        if ds>=every or (abs(dy)>D(8) and ds>1.):
            since+=ds; r=np.sqrt(ds); f=np.exp(-ds/tlen); tg=tg*f+g.normal(0,tgain*np.sqrt(1-f*f),n); turn=dy*(1+tg)+b*ds+g.normal(0,np.sqrt((D(yaw_n)*r)**2+vy+(.01*dy)**2),n); m=h+turn/2; h=h+turn; st=ds*sc
            q=.5*turn; ch=np.where(np.abs(q)<1e-3,1.,np.sin(q)/np.where(q==0,1,q))
            pos=pos+(st*ch)[:,None]*np.column_stack([np.cos(m),np.sin(m)])+g.normal(0,pos_n*r,(n,2)); sc=np.clip(sc+g.normal(0,rw_scale*r,n),.5,2.); b=b+g.normal(0,D(.0002)*r,n)
            L=M.loglik(pos,h); L=np.logaddexp(L,-floor); lw+=rate*ds*L; lw-=lw.max(); w=np.exp(lw); w/=w.sum()
            # densest cluster, not just the single best particle
            c=np.round((pos-pos.min(0))/20).astype(int); c=c[:,0]*(c[:,1].max()+1)+c[:,1]; cw=np.bincount(c,w) if c.max()<200000 else None; top=c==cw.argmax() if cw is not None else np.arange(n)==w.argmax(); ctr=np.average(pos[top],axis=0,weights=w[top]+1e-300)
            ne=np.linalg.norm(pos-ctr,axis=1)<near; ww=w*ne; ww/=ww.sum(); est=ww@pos; eh=np.angle(ww@np.exp(1j*h)); fsc=ww@sc
            mu=w@pos; sd=np.sqrt(w@((pos-est)**2).sum(1)); fit=.98*fit+.02*(w@L)
            if 1/(w@w)<n/2:
                k=np.searchsorted(np.cumsum(w),(g.random()+np.arange(n))/n).clip(0,n-1); pos,h,sc,b,tg=pos[k],h[k],sc[k],b[k],tg[k]; lw=np.zeros(n)
                if inject>0: x=g.random(n)<inject*(1+9*(fit<-2.)); c=x.sum(); h[x]+=g.normal(0,D(ih),c); pos[x]+=g.normal(0,ip,(c,2)); lw[x]=-icost  # a nudge is unlikely, so it must earn its place
                if reloc>0:
                    lost=lost+since if fit<lostfit else 0.; since=0.
                    if lost>60:  # path no longer fits the roads: try roads nearby, the search widening with distance
                        R=min(40+.25*lost,400); c=int(n*reloc); th=g.random(4*c)*2*np.pi; q=est+np.column_stack([np.cos(th),np.sin(th)])*(R*np.sqrt(g.random(4*c)))[:,None]
                        dd,ii=M.t2.query(q); ii=ii[dd<15][:c]; c=len(ii); x=g.choice(n,c,replace=False); pos[x]=M.P[ii]+g.normal(0,3,(c,2)); h[x]=M.A[ii]+g.normal(0,D(5),c); lw[x]=-icost
            ds=dy=vy=0.
        out[i]=(*est,eh,sd,fit)
    return out
def score(e): return np.array([np.median(e),np.percentile(e,95),e.max(),100*np.mean(e<10),100*np.mean(e<25)])
