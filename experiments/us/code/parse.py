import sys,struct,json,collections
S=sys.argv[1]; r=[]
for c in range(1,11):
    b=open(f"{S}/idx/tails/{c}.bin","rb").read(); o=0
    while b[o:o+4]==b"PK\1\2":
        m,=struct.unpack("<H",b[o+10:o+12]); cs,us=struct.unpack("<II",b[o+20:o+28]); n,e,k=struct.unpack("<HHH",b[o+28:o+34]); h,=struct.unpack("<I",b[o+42:o+46])
        name=b[o+46:o+46+n].decode(); x=b[o+46+n:o+46+n+e]; i=0
        while i+4<=len(x):
            t,l=struct.unpack("<HH",x[i:i+4]); d=x[i+4:i+4+l]; i+=4+l
            if t==1:
                q=list(struct.unpack(f"<{l//8}Q",d[:l//8*8]))
                if us==0xffffffff: us=q.pop(0)
                if cs==0xffffffff: cs=q.pop(0)
                if h==0xffffffff: h=q.pop(0)
        r.append((c,name,us,cs,h,m)); o+=46+n+e+k
json.dump(r,open(S+"/idx/index.json","w"))
segs=collections.defaultdict(set)
for c,n,*_ in r:
    if n.endswith("video.hevc"):
        p=n.split("/"); segs[(c,p[-3])].add(int(p[-2]))
print(len(r),"entries",len(segs),"routes")
for k,v in sorted(segs.items(),key=lambda kv:-len(kv[1]))[:30]: print(k,len(v),min(v),max(v))
v=[x for x in r if x[1].endswith("video.hevc")][0]; base=v[1].rsplit("/",1)[0]+"/"
for x in r:
    if x[1].startswith(base): print(x[1][len(base):],x[2],x[3],"method",x[5])
