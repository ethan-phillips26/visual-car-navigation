"""Ranged fetch from the comma2k19 zips. fetch(S, entries, workers): entries from index.json, written to S/c2k/."""
import json,os,struct,zlib,threading,time,requests,collections
from concurrent.futures import ThreadPoolExecutor
U="https://huggingface.co/datasets/commaai/comma2k19/resolve/main/raw_data/Chunk_%d.zip"
_u={}; _l=threading.Lock(); _t=threading.local()
def cdn(c,fresh=False):
    with _l:
        if fresh or c not in _u:
            _u[c]=requests.get(U%c,headers={"Range":"bytes=0-0"},timeout=20,stream=True).url
        return _u[c]
def rng(c,a,b):
    s=getattr(_t,"s",None) or requests.Session(); _t.s=s; e=None
    for k in range(6):
        try:
            q=s.get(cdn(c,k>1),headers={"Range":f"bytes={a}-{b}"},timeout=(8,40))
            if q.status_code==206 and len(q.content)==b-a+1: return q.content
            e=q.status_code
        except requests.RequestException as x: e=x
        time.sleep(0.5*(k+1))
    raise RuntimeError(f"chunk {c}: {e}")
def path(S,n):
    p=os.path.realpath(os.path.join(S,"c2k",n)); assert p.startswith(os.path.realpath(S)+"/c2k/"),n; return p
def fetch(S,entries,workers=24,gap=100000):
    todo=[e for e in entries if e[3] and not os.path.exists(path(S,e[1]))]
    todo.sort(key=lambda e:(e[0],e[4])); groups=[]
    for e in todo:
        end=e[4]+30+len(e[1])+e[3]+300
        if groups and groups[-1][0]==e[0] and e[4]-groups[-1][2]<gap and end-groups[-1][1]<4e7: groups[-1][2]=end; groups[-1][3].append(e)
        else: groups.append([e[0],e[4],end,[e]])
    def go(g):
        c,a,b,es=g
        try: blob=rng(c,a,b)
        except Exception as x: return str(x)
        for _,n,us,cs,h,m in es:
            o=h-a; nl,el=struct.unpack("<HH",blob[o+26:o+30]); raw=blob[o+30+nl+el:o+30+nl+el+cs]
            d=zlib.decompress(raw,-15) if m==8 else raw
            if len(d)!=us: return "bad size "+n
            p=path(S,n); os.makedirs(os.path.dirname(p),exist_ok=True); open(p+".tmp","wb").write(d); os.rename(p+".tmp",p)
    with ThreadPoolExecutor(workers) as ex: bad=[x for x in ex.map(go,groups) if x]
    print(f"{len(todo)} files in {len(groups)} requests, {sum(g[2]-g[1] for g in groups)/1e6:.0f} MB, failures {len(bad)} {bad[:2]}",flush=True)
