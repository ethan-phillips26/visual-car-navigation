import sys,json,time; S,which,kind,w=sys.argv[1:5]; sys.path.insert(0,S+"/code"); from fetch import *; import sets
r=json.load(open(S+"/idx/index.json")); t=time.time()
if which=="ALL": runs=[(x['chunk'],x['route'],x['s0'],x['s1']) for x in json.load(open(S+"/idx/runs.json"))]
else: runs=list((sets.DEV if which=="DEV" else sets.HELD).values())
keep=set(f"Chunk_{c}/{rt}/{s}/" for c,rt,a,b in runs for s in range(a,b+1))
def ok(n):
    p=n.split("/"); 
    if "/".join(p[:3])+"/" not in keep: return False
    if kind=="video": return n.endswith("video.hevc")
    return any(k in n for k in("CAN/speed/","CAN/wheel_speed/","CAN/steering_angle/","IMU/gyro_uncalibrated/","IMU/gyro/","IMU/accelerometer/","global_pose/frame_orientations"))
fetch(S,[x for x in r if ok(x[1])],int(w)); print(round(time.time()-t),"s")
