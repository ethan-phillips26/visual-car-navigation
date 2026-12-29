import sys,numpy as np,ev,sets,roads,mapf,multiprocessing as mp
if __name__=="__main__":
    ev.M=mapf.Map(*roads.load(ev.S+"/osm/sf.json"))
    with mp.get_context("fork").Pool(18) as P: R=P.map(ev.one,[(n,"obd+cam",s,{}) for n in sets.DEV for s in range(12)],chunksize=1)
    L=[r for r in R if r[3][2]>300]; print("lost",[(r[0],r[2],round(r[3][2])) for r in L],"of",len(R))
    for n,_,s,sc,e,r in L[:2]:
        p=ev.prep(n); D,Y=ev.inputs(p,"obd+cam"); H=p["head"]; k0=int(np.argmax(e>100)); print(n,s,"first >100 m at",k0/10,"s")
        for k in range(max(k0-900,0),min(k0+700,len(e)-100),50):
            print("  %4d s err %4.0f sd %4.0f fit %5.1f hdg err %4.0f v %4.1f turn5s true %4.0f cam %4.0f q %.2f"%(k/10,e[k],r[k,3],r[k,4],np.degrees(np.angle(np.exp(1j*(r[k,2]-H[k])))),p["vtrue"][k],np.degrees(H[k+50]-H[k]),np.degrees(Y[k+1:k+51].sum()),p["ego_s"][k:k+50,2].mean()))
