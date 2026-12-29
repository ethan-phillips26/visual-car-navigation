import sys,json; S=sys.argv[1]; sys.path.insert(0,S+"/code"); from fetch import *
r=json.load(open(S+"/idx/index.json"))
fetch(S,[x for x in r if "/global_pose/" in x[1] and x[1].split("/")[-1] in("frame_times","frame_positions","frame_velocities")],48)
