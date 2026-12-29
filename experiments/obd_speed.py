"""Degrade recorded speed to resemble OBD-II: whole km/h, 2 Hz, 3% high. Writes obd_NNNN.npz."""
import numpy as np, sys
S = sys.argv[1]  # folder holding vo_NNNN.npz from vo.py
for n in ["0027","0034","0018","0033"]:
    d=dict(np.load(f"{S}/vo_{n}.npz")); t=d["t"]; dt=np.diff(t,prepend=t[0])
    v=np.divide(d["dist_speed"],dt,out=np.zeros_like(dt),where=dt>0)*3.6
    # whole km/h (truncated), refreshed twice a second, reading 3% high
    tick=np.searchsorted(t, np.floor(t*2)/2)
    d["dist_speed"]=np.floor(v[tick]*1.03)/3.6*dt
    np.savez(f"{S}/obd_{n}.npz",**d)
