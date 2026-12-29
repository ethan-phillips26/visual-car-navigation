import numpy as np,ev,sets,sys,multiprocessing as mp
def f(n):
    p=ev.prep(n); H=p["head"]; tr=np.diff(H,prepend=H[0]); o=n
    for m in("obd+cam","obd+fus","obd+gyro"):
        D,c=ev.inputs(p,m); e=np.degrees(np.cumsum(c-tr)); k=np.arange(0,len(e)-100,100); a=e[k+100]-e[k]; o+=" | %s 10 s rms %.2f end %.0f"%(m[4:],np.sqrt((a**2).mean()),e[-1])
    return o
if __name__=="__main__":
    with mp.get_context("fork").Pool(6) as P: print("\n".join(P.map(f,list(getattr(sets,sys.argv[1])))))
