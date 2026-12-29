# Fetch only the central directory of each chunk (EOCD -> exact range), all chunks in parallel.
import sys,struct,time,requests
from concurrent.futures import ThreadPoolExecutor
out=sys.argv[1]
U="https://huggingface.co/datasets/commaai/comma2k19/resolve/main/raw_data/Chunk_%d.zip"
def get(u,r):
    for k in range(3):
        try:
            q=requests.get(u,headers={"Range":r},timeout=(8,15)); assert q.status_code==206,q.status_code
            return q
        except Exception as e: err=e
    raise err
def f(c):
    t=time.time()
    try:
        q=get(U%c,"bytes=-65536"); b=q.content; size=int(q.headers["Content-Range"].split("/")[1])
        i=b.rfind(b"PK\5\6"); n,cs,co=struct.unpack("<HII",b[i+10:i+20])
        j=b.rfind(b"PK\6\6")
        if j>=0: n,cs,co=struct.unpack("<QQQ",b[j+32:j+56])
        t1=time.time()-t
        cd=get(U%c,f"bytes={co}-{size-1}").content
        assert len(cd)==size-co
        open(f"{out}/{c}.bin","wb").write(cd); open(f"{out}/{c}.off","w").write(str(co))
        return f"chunk {c}: {n} entries, dir {cs/1e6:.1f} MB, eocd {t1:.1f}s total {time.time()-t:.1f}s"
    except Exception as e: return f"chunk {c}: FAILED {e!r} {time.time()-t:.1f}s"
with ThreadPoolExecutor(10) as ex:
    for l in ex.map(f,range(1,11)): print(l,flush=True)
