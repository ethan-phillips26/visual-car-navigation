"""usage: get_kitti.py OUT_DIR [DRIVE ...]  -- camera 0 and GPS of KITTI raw drives (CC BY-NC-SA)."""
import os, sys, time, zlib, struct, requests
from remotezip import RemoteZip
out = os.path.realpath(sys.argv[1])
B = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"

def rng(url, a, b):
    buf = bytearray()
    for attempt in range(30):
        try:
            with requests.get(url, headers={"Range": f"bytes={a+len(buf)}-{b}"}, stream=True, timeout=60) as r:
                assert r.status_code == 206, r.status_code
                for c in r.iter_content(1 << 20): buf += c
            if len(buf) >= b - a + 1: return bytes(buf)
        except requests.RequestException as e:
            print("retry", type(e).__name__, flush=True); time.sleep(3)
    raise SystemExit("download failed")

def save(name, data):
    path = os.path.realpath(os.path.join(out, name))
    assert path.startswith(out + os.sep)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").write(data)

def retry(f):
    for i in range(10):
        try: return f()
        except Exception as e: print("retry", type(e).__name__, flush=True); time.sleep(3)
    raise SystemExit("failed")

def calib():
    with RemoteZip(f"{B}/2011_09_30_calib.zip") as z:
        for n in z.namelist():
            if not n.endswith("/"): save(n, z.read(n))
retry(calib)

for d in [f"2011_09_30_drive_{n}" for n in (sys.argv[2:] or ["0027", "0034", "0018", "0033"])]:
    url = f"{B}/{d}/{d}_sync.zip"
    def index():
        with RemoteZip(url) as z: return sorted(z.infolist(), key=lambda i: i.header_offset)
    infos = retry(index)
    want = [("/image_00/" in i.filename or "/oxts/" in i.filename) and not i.filename.endswith("/") for i in infos]
    k = 0
    while k < len(infos):
        if not want[k]: k += 1; continue
        j = k
        while j + 1 < len(infos) and want[j + 1]: j += 1
        a = infos[k].header_offset
        last = infos[j]
        b = infos[j + 1].header_offset - 1 if j + 1 < len(infos) else last.header_offset + last.compress_size + 1023
        blob = rng(url, a, b)
        for i in infos[k:j + 1]:
            o = i.header_offset - a
            nl, el = struct.unpack("<HH", blob[o + 26:o + 30])
            raw = blob[o + 30 + nl + el:o + 30 + nl + el + i.compress_size]
            data = zlib.decompress(raw, -15) if i.compress_type == 8 else raw
            assert zlib.crc32(data) == i.CRC, i.filename
            save(i.filename, data)
        k = j + 1
    print(d, "done", flush=True)
