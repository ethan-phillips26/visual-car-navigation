"""Point tracks between two half-size greyscale frames 0.1 s apart.

Learns which image cells never move while the car does (hood, dashboard, reflections) and skips
them. Taken from experiments/us/code/tracks.py.
"""
import cv2
import numpy as np


class Tracker:
    """Learns which image cells never move while the car does (hood, dashboard, reflections, dirt) and skips them."""
    C=18
    def __init__(s,shape): s.g=np.zeros((shape[0]//s.C+1,shape[1]//s.C+1),np.float32); s.shape=shape
    def mask(s):
        m=(s.g<3).astype(np.uint8)*255; h,w=s.shape
        return np.repeat(np.repeat(m,s.C,0),s.C,1)[:h,:w].copy()
    def detect(s,g):
        h,w=g.shape; M=s.mask(); r=slice(int(.54*h),int(.92*h)),slice(int(.15*w),int(.85*w))
        a=cv2.goodFeaturesToTrack(g,300,.005,9,mask=M); b=cv2.goodFeaturesToTrack(g[r],150,.01,9,mask=M[r].copy())
        L=[x.reshape(-1,2)+o for x,o in((a,(0,0)),(b,(r[1].start,r[0].start))) if x is not None]
        return np.concatenate(L).astype(np.float32) if L else np.zeros((0,2),np.float32)
    def track(s,A,B):
        p=s.detect(A)
        if len(p)<8: return np.zeros((0,4),np.float32)
        k=dict(winSize=(17,17),maxLevel=4,criteria=(3,20,.03))
        q,o,_=cv2.calcOpticalFlowPyrLK(A,B,p[:,None],None,**k); r,o2,_=cv2.calcOpticalFlowPyrLK(B,A,q,None,**k)
        m=(o.ravel()==1)&(o2.ravel()==1)&(np.abs(r[:,0]-p).max(1)<.5); p=p[m]; q=q[m,0]; f=np.abs(q-p).max(1)
        if len(f)>=20 and np.percentile(f,85)>2.5:  # the car is moving
            c=(p[:,1]//s.C).astype(int),(p[:,0]//s.C).astype(int); d=np.where(f<.35,1.,np.where(f>1.2,-2.,0.)); far=(np.hypot(p[:,0]-s.shape[1]/2,p[:,1]-s.shape[0]/2)>90)
            np.add.at(s.g,c,d*far); s.g*=.998; np.clip(s.g,-6,12,out=s.g)
        keep=s.g[(p[:,1]//s.C).astype(int),(p[:,0]//s.C).astype(int)]<3
        return np.column_stack([p,q])[keep]
