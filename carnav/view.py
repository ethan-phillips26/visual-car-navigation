"""A page on this computer that shows the running navigator: camera picture, roads, position, GPS.

Served on 127.0.0.1 only: it shows where the user is.
"""
import json
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

RADIUS = 400.0      # m of road drawn round the car

PAGE = """<!doctype html><meta charset=utf-8><title>Carnav live</title>
<style>body{margin:0;background:#111;color:#ddd;font:16px system-ui;display:flex;height:100vh}
#l{width:38%;padding:12px;box-sizing:border-box}img{width:100%;background:#222}canvas{flex:1;min-width:0;height:100vh}
b{color:#fff}.e{color:#4af}.g{color:#fb3}</style>
<div id=l><img id=i alt="camera"><p id=t>Waiting for a position</p>
<p><span class=e>&#9679; camera position</span> &nbsp; <span class=g>&#9679; phone GPS</span></p></div><canvas id=c></canvas>
<script>
const $=q=>document.getElementById(q),c=$('c'),x=c.getContext('2d');let roads=[],s=null;
async function get(u){const r=await fetch(u);if(!r.ok)throw 0;return r.json()}
function draw(){c.width=c.clientWidth;c.height=c.clientHeight;if(!s||!s.xy)return;
 const k=Math.min(c.width,c.height)/500,p=q=>[c.width/2+(q[0]-s.xy[0])*k,c.height/2-(q[1]-s.xy[1])*k];
 const dot=(q,r,f)=>{const[a,b]=p(q);x.fillStyle=f;x.beginPath();x.arc(a,b,r,0,7);x.fill()};
 for(const r of roads)dot(r,2,'#555');for(const q of s.trail)dot(q,2,'#247');
 if(s.gps)dot(s.gps,8,'#fb3');dot(s.xy,9,'#4af');
 const h=s.compass*Math.PI/180,[a,b]=p(s.xy);x.strokeStyle='#fff';x.lineWidth=3;x.beginPath();x.moveTo(a,b);
 x.lineTo(a+22*Math.sin(h),b-22*Math.cos(h));x.stroke()}
async function tick(){try{s=await get('/state');if(s.xy){$('t').innerHTML=
 `<b>${s.kmh} km/h</b>, uncertain by ${s.spread} m<br>`+(s.error==null?'no GPS to compare with':`GPS says ${s.error} m away`);draw()}
 $('i').src='/frame.jpg?'+Date.now()}catch(e){$('t').textContent='The navigator is not running.'}setTimeout(tick,250)}
async function road(){try{roads=await get('/roads')}catch(e){}setTimeout(road,2000)}
tick();road()</script>"""


class View:
    def __init__(self, picture, port=8765):
        """picture() -> the latest JPEG or None."""
        self.picture = picture
        self.state, self.map, self.xy = {}, None, None
        self.trail = deque(maxlen=600)
        view = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.headers.get("Host") not in view.hosts:      # another site pointing its name here
                    return self.send_error(403)
                path = self.path.split("?")[0]
                if path == "/":
                    self.reply("text/html; charset=utf-8", PAGE.encode())
                elif path == "/state":
                    self.reply("application/json", json.dumps(view.state).encode())
                elif path == "/roads":
                    self.reply("application/json", json.dumps(view.roads()).encode())
                elif path == "/frame.jpg" and view.picture():
                    self.reply("image/jpeg", view.picture())
                else:
                    self.send_error(404)

            def reply(self, kind, body):
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    self.wfile.write(body)
                except OSError:
                    pass

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.server.daemon_threads = True
        port = self.server.server_address[1]
        self.hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
        self.url = f"http://127.0.0.1:{port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def roads(self):
        m, xy = self.map, self.xy
        if m is None:
            return []
        near = m.t2.query_ball_point(xy, RADIUS)
        return np.asarray(m.t2.data)[near][::2].round(1).tolist()

    def update(self, est, roadmap, gps, error):
        """gps: (lat, lon) or None."""
        local = roadmap.local
        xy = [round(float(v), 1) for v in local.xy([est.lat], [est.lon])[0]]
        if not self.trail or np.hypot(xy[0] - self.trail[-1][0], xy[1] - self.trail[-1][1]) > 2:
            self.trail.append(xy)
        self.map, self.xy = roadmap, xy
        self.state = dict(xy=xy, compass=round(est.compass, 1), kmh=round(est.speed * 3.6), spread=round(est.spread),
                          trail=list(self.trail), error=None if error is None else round(error),
                          gps=None if gps is None else [round(float(v), 1) for v in local.xy([gps[0]], [gps[1]])[0]])

    def close(self):
        self.server.shutdown()
        self.server.server_close()
