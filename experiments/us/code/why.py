import sys,numpy as np,ev,sets,roads,mapf
n,mode=sys.argv[1:3]; ev.M=mapf.Map(*roads.load(ev.S+"/osm/sf.json")); _,_,_,sc,e,r=ev.one((n,mode,0,{})); p=ev.prep(n); print(np.round(sc,1))
d=r[:,:2]-p["truth"]; h=p["head"]; al=d[:,0]*np.cos(h)+d[:,1]*np.sin(h); cr=-d[:,0]*np.sin(h)+d[:,1]*np.cos(h)
D,Y=ev.inputs(p,mode); tr=p["vtrue"]*p["dt"]; T=len(e)
_,i=__import__("scipy.spatial",fromlist=["x"]).cKDTree(ev.M.P).query(p["truth"])
print("  s   err along cross | sd fit | hdg err | v  turn10s(true/used) | truth off mapped road m")
for k in range(0,T,100 if T<9000 else 150):
    s=slice(k,min(k+100,T-1)); print("%4d %5.0f %5.0f %5.0f | %4.0f %5.1f | %5.0f | %4.1f %5.0f %5.0f | dist true/used %4.0f %4.0f | %.0f"%(k/10,e[k],al[k],cr[k],r[k,3],r[k,4],np.degrees(np.angle(np.exp(1j*(r[k,2]-h[k])))),p["vtrue"][k],np.degrees(h[s.stop]-h[s.start]),np.degrees(Y[s].sum()),tr[s].sum(),D[s].sum(),np.linalg.norm(p["truth"][k]-ev.M.P[i[k]])))
