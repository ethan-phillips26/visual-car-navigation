import sys,requests,json,collections
q='[out:json][timeout:50];way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|service)(_link)?$"](37.555,-122.495,37.745,-122.385);out geom;'
for h in("https://overpass-api.de/api/interpreter","https://overpass.kumi.systems/api/interpreter"):
    try:
        r=requests.post(h,data={"data":q},headers={"User-Agent":"road-matching-test/0.2"},timeout=55); r.raise_for_status(); break
    except Exception as e: print(h,repr(e)[:200])
j=r.json()["elements"]; open(sys.argv[1],"w").write(r.text)
print(len(j),len(r.content)/1e6,"MB",collections.Counter(w["tags"]["highway"] for w in j).most_common(9)); print("oneway",sum(w["tags"].get("oneway")=="yes" for w in j), {k:v for k,v in j[0].items() if k!='geometry'})
