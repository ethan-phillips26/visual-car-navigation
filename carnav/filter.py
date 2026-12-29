"""Road-map particle filter, one step at a time.

State per particle: x, y, heading, distance scale, heading drift per metre, turn gain error.
Same algorithm and random-number order as experiments/us/code/mapf.py.
"""
from dataclasses import dataclass, replace

import numpy as np


@dataclass
class Params:
    n: int = 3000
    nmax: int = 0              # grow to this many while the cloud is wide (0: always n)
    nsd: float = 20.0          # ... n particles per this many metres of spread
    scale0: float = 1.0
    sscale: float = .04        # start spread of distance scale (an OBD adapter may read several % off)
    rw_scale: float = .0007    # distance scale random walk per sqrt(m)
    yaw_n: float = .1          # turn noise, deg per sqrt(m)
    drift: float = .01         # 1 sigma of constant heading drift, deg per m
    pos_n: float = .05         # position noise, m per sqrt(m)
    every: float = 4.0         # metres between map updates
    rate: float = .09          # map evidence per metre
    floor: float = 6.0         # worst log-likelihood (car parks, map errors)
    p0: float = 10.0           # start position spread, m
    h0: float = 5.0            # start heading spread, deg
    near: float = 30.0         # radius of the cluster that is averaged, m
    inject: float = .01        # share of particles nudged at each resample
    ih: float = 12.0           # nudge spread, deg
    ip: float = 12.0           # nudge spread, m
    reloc: float = .05         # share of particles moved to nearby roads when lost
    lostfit: float = -2.5
    icost: float = 3.0         # log-probability a nudged particle starts behind by
    tgain: float = .01         # turn gain error, 1 sigma
    tlen: float = 30.0         # correlation length of the turn gain error, m
    gbias: float = 0.0         # leftover gyro zero error, deg/s, 1 sigma at the start (0: off)
    gbias_rw: float = .002     # its random walk, deg/s per sqrt(s)
    # recovery (FilterBank): when the filters disagree badly, go back to the last point they were sure
    # of and replay the odometry since then with many more particles
    rescue: int = 0            # particles in the replay (0: off)
    trig: float = 150.0        # uncertainty that sets it off, m
    conf: float = 25.0         # uncertainty below which a checkpoint is taken, m
    back: float = 800.0        # use a checkpoint at least this far back, m
    accept: float = 50.0       # take the result only if its own spread is below this, m
    pace: int = 1              # map updates of the replay per step, so it never stalls (0: all at once)


class MapFilter:
    def __init__(self, roadmap, start_xy, start_heading, params=None, seed=0):
        """start_heading None: unknown. Particles then start on the roads around start_xy, each facing
        along its road (two-way roads get both directions)."""
        self.M = roadmap
        p = self.p = params or Params()
        g = self.g = np.random.default_rng(seed)
        D = np.radians
        n = p.n
        if start_heading is None:
            self.pos, self.h = self._on_roads(np.asarray(start_xy, float))
            start_heading = 0.0
        else:
            self.pos = np.asarray(start_xy, float) + g.normal(0, p.p0, (n, 2))
            self.h = start_heading + g.normal(0, D(p.h0), n)
        self.sc = g.normal(p.scale0, p.sscale, n)
        self.b = g.normal(0, D(p.drift), n)
        self.lw = np.zeros(n)
        self.tg = g.normal(0, p.tgain, n)
        self.ds = self.dy = self.vy = 0.0
        self.est = self.pos.mean(0)
        self.eh = start_heading
        self.sd = p.p0
        self.fit = 0.0
        self.lost = self.since = 0.0
        self.gb = g.normal(0, D(p.gbias), n) if p.gbias else None
        self.T = 0.0
        self.fsc = None
        self.i = 0
        self.updates = 0           # map updates made so far
        self.weights = np.full(n, 1.0 / n)

    def _on_roads(self, start):
        p, g, M, n = self.p, self.g, self.M, self.p.n
        radius = max(2.5 * p.p0, 25.0)
        near = []
        while not len(near) and radius < 2000:
            near = M.t2.query_ball_point(start, radius)
            radius *= 2
        if not len(near):      # no road anywhere near: any heading, around the given point
            return start + g.normal(0, p.p0, (n, 2)), g.uniform(-np.pi, np.pi, n)
        near = np.asarray(near)
        d = np.linalg.norm(M.P[near] - start, axis=1)
        w = np.exp(-.5 * (d / max(p.p0, 10.0)) ** 2) + 1e-6
        i = near[g.choice(len(near), n, p=w / w.sum())]
        return M.P[i] + g.normal(0, 3, (n, 2)), M.A[i] + g.normal(0, np.radians(p.h0), n)

    def step(self, dist, yaw, yaw_sig=0.0, dt=0.1):
        """Advance by `dist` m and `yaw` rad (left positive). Returns (x, y, heading, sd, fit)."""
        p, g, M, D, n = self.p, self.g, self.M, np.radians, len(self.lw)
        if dist < 0:
            return self._back(-dist, yaw, yaw_sig, dt)
        self.ds += dist
        self.dy += yaw
        self.vy += yaw_sig ** 2
        if dist > 0 or yaw != 0:
            self.T += dt
        if dist > 0:
            a = self.eh + yaw / 2
            self.eh += yaw
            d = np.array([np.cos(a), np.sin(a)])
            if self.i and self.fsc is not None:
                self.est = self.est + dist * d * self.fsc
            else:
                self.est = self.est + dist * d
        ds, dy = self.ds, self.dy
        if ds >= p.every or (abs(dy) > D(8) and ds > 1.0):
            self.since += ds
            self.updates += 1
            r = np.sqrt(ds)
            f = np.exp(-ds / p.tlen)
            self.tg = self.tg * f + g.normal(0, p.tgain * np.sqrt(1 - f * f), n)
            turn = dy * (1 + self.tg) + self.b * ds + g.normal(0, np.sqrt((D(p.yaw_n) * r) ** 2 + self.vy + (.01 * dy) ** 2), n)
            gb = self.gb
            if gb is not None:
                turn = turn - gb * self.T
                gb = gb + g.normal(0, D(p.gbias_rw) * np.sqrt(self.T), n)
            m = self.h + turn / 2
            h = self.h + turn
            st = ds * self.sc
            q = .5 * turn
            ch = np.where(np.abs(q) < 1e-3, 1.0, np.sin(q) / np.where(q == 0, 1, q))
            pos = self.pos + (st * ch)[:, None] * np.column_stack([np.cos(m), np.sin(m)]) + g.normal(0, p.pos_n * r, (n, 2))
            sc = np.clip(self.sc + g.normal(0, p.rw_scale * r, n), .5, 2.0)
            b = self.b + g.normal(0, D(.0002) * r, n)
            tg = self.tg
            L = M.loglik(pos, h)
            L = np.logaddexp(L, -p.floor)
            lw = self.lw + p.rate * ds * L
            lw -= lw.max()
            w = np.exp(lw)
            w /= w.sum()
            # densest cluster, not just the single best particle
            c = np.round((pos - pos.min(0)) / 20).astype(int)
            c = c[:, 0] * (c[:, 1].max() + 1) + c[:, 1]
            if c.max() < 200000:
                cw = np.bincount(c, w)
                top = c == cw.argmax()
            else:
                top = np.arange(n) == w.argmax()
            ctr = np.average(pos[top], axis=0, weights=w[top] + 1e-300)
            ne = np.linalg.norm(pos - ctr, axis=1) < p.near
            ww = w * ne
            ww /= ww.sum()
            self.est = ww @ pos
            self.eh = np.angle(ww @ np.exp(1j * h))
            self.fsc = ww @ sc
            self.sd = np.sqrt(w @ ((pos - self.est) ** 2).sum(1))
            self.fit = .98 * self.fit + .02 * (w @ L)
            self.near_share = float((w * ne).sum())
            if 1 / (w @ w) < n / 2:
                m = int(np.clip(p.n * self.sd / p.nsd, p.n, p.nmax)) if p.nmax > p.n else n
                k = np.searchsorted(np.cumsum(w), (g.random() + np.arange(m)) / m).clip(0, n - 1)
                pos, h, sc, b, tg = pos[k], h[k], sc[k], b[k], tg[k]
                if gb is not None:
                    gb = gb[k]
                n = m
                lw = np.zeros(n)
                w = np.full(n, 1.0 / n)
                if p.inject > 0:  # a nudge is unlikely, so it must earn its place
                    x = g.random(n) < p.inject * (1 + 9 * (self.fit < -2.0))
                    c = x.sum()
                    h[x] += g.normal(0, D(p.ih), c)
                    pos[x] += g.normal(0, p.ip, (c, 2))
                    lw[x] = -p.icost
                if p.reloc > 0:
                    self.lost = self.lost + self.since if self.fit < p.lostfit else 0.0
                    self.since = 0.0
                    if self.lost > 60:  # path no longer fits the roads: try roads nearby, widening with distance
                        self._relocate(pos, h, lw)
            self.pos, self.h, self.sc, self.b, self.tg, self.lw, self.weights = pos, h, sc, b, tg, lw, w
            self.gb = gb
            self.ds = self.dy = self.vy = self.T = 0.0
        self.i += 1
        return self.est[0], self.est[1], self.eh, self.sd, self.fit

    def adopt(self, other):
        """Take over another filter's belief: draw this filter's particles from its particles."""
        w = other.weights
        n = self.p.n
        k = np.searchsorted(np.cumsum(w), (self.g.random() + np.arange(n)) / n).clip(0, len(w) - 1)
        self.pos, self.h, self.sc = other.pos[k].copy(), other.h[k].copy(), other.sc[k].copy()
        self.b, self.tg = other.b[k].copy(), other.tg[k].copy()
        self.gb = None if other.gb is None else other.gb[k].copy()
        self.lw, self.weights = np.zeros(n), np.full(n, 1.0 / n)
        for a in ("eh", "fit", "fsc", "sd", "ds", "dy", "vy", "T", "i"):
            setattr(self, a, getattr(other, a))
        self.est = other.est.copy()
        self.lost = self.since = 0.0

    def _back(self, dist, yaw, yaw_sig, dt):
        """Backing up: move and turn the particles at once. No map update: this is a parking space or a
        driveway far more often than a mapped road."""
        g, D, n = self.g, np.radians, len(self.lw)
        turn = yaw * (1 + self.tg) + g.normal(0, yaw_sig + D(.05), n)
        m = self.h + self.dy + turn / 2          # self.dy: turning the particles have not been given yet
        self.pos = self.pos - (dist * self.sc)[:, None] * np.column_stack([np.cos(m), np.sin(m)])
        self.h = self.h + turn
        scale = self.fsc if self.fsc is not None else self.p.scale0
        a = self.eh + yaw / 2
        self.est = self.est - dist * scale * np.array([np.cos(a), np.sin(a)])
        self.eh += yaw
        self.T += dt
        return self.est[0], self.est[1], self.eh, self.sd, self.fit

    def _relocate(self, pos, h, lw):
        p, g, M, D, n = self.p, self.g, self.M, np.radians, len(lw)
        R = min(40 + .25 * self.lost, 400)
        c = int(n * p.reloc)
        th = g.random(4 * c) * 2 * np.pi
        q = self.est + np.column_stack([np.cos(th), np.sin(th)]) * (R * np.sqrt(g.random(4 * c)))[:, None]
        dd, ii = M.t2.query(q)
        ii = ii[dd < 15][:c]
        c = len(ii)
        x = g.choice(n, c, replace=False)
        pos[x] = M.P[ii] + g.normal(0, 3, (c, 2))
        h[x] = M.A[ii] + g.normal(0, D(5), c)
        lw[x] = -p.icost


# What the live pipeline runs: five filters of 1500 particles (7500 in all).
BANK, BANK_PARTICLES = 5, 1500


class FilterBank:
    """`k` independent filters (different random seeds) on the same inputs.

    A single particle filter can settle confidently on the wrong road, so its own spread says little
    about whether it is right. Filters that disagree do: the spread between them is the honest doubt.
    The position is their coordinate-wise median.
    """

    def __init__(self, roadmap, start_xy, start_heading, params=None, seed=0, k=3):
        self.filters = [MapFilter(roadmap, start_xy, start_heading, params, seed=seed * 100 + j if k > 1 else seed)
                        for j in range(k)]
        self.spread = 0.0       # furthest member from the reported position, m
        self.M, self.p, self.seed = roadmap, params or Params(), seed
        self.driven, self.count = 0.0, 0
        self.history, self.base = [], 0      # odometry since step `base`, for the replay
        self.checks = []                     # (step, metres driven, xy, heading, scale) when sure
        if start_heading is not None:
            self.checks.append((0, 0.0, np.asarray(start_xy, float), float(start_heading), None))
        self.quiet_until = 0.0
        self.job = None                      # [replay filter, next step to feed it] while one runs
        self.rescues = []                    # (step, accepted, spread of the replay) for the log

    def set_map(self, roadmap):
        self.M = roadmap
        for f in self.filters:
            f.M = roadmap

    def step(self, dist, yaw, yaw_sig=0.0, dt=0.1):
        """Returns (x, y, heading, uncertainty, fit). Uncertainty is the larger of the disagreement
        between the filters and their typical particle spread."""
        out = self._combine([f.step(dist, yaw, yaw_sig, dt) for f in self.filters])
        if self.p.rescue:
            out = self._watch(out, (dist, yaw, yaw_sig, dt))
        return out

    def _combine(self, out):
        if len(out) == 1:
            return out[0]
        a = np.array(out)
        x, y = np.median(a[:, 0]), np.median(a[:, 1])
        d = np.hypot(a[:, 0] - x, a[:, 1] - y)
        i = int(d.argmin())
        self.spread = float(d.max())
        return x, y, a[i, 2], max(self.spread, float(np.median(a[:, 3]))), a[i, 4]

    def _watch(self, out, inputs):
        p = self.p
        x, y, h, sd, fit = out
        self.history.append(inputs)
        self.count += 1
        self.driven += max(inputs[0], 0.0)
        if self.job is not None:
            return self._replay(out)
        if sd < p.conf and fit > -1.5:
            if not self.checks or self.driven - self.checks[-1][1] > 200:
                scales = [f.fsc for f in self.filters if f.fsc is not None]
                self.checks.append((self.count, self.driven, np.array([x, y]), h,
                                    float(np.mean(scales)) if scales else None))
                # keep a few checkpoints and only the odometry they need
                while len(self.checks) > 2 and self.driven - self.checks[1][1] >= p.back:
                    self.checks.pop(0)
                drop = self.checks[0][0] - self.base
                del self.history[:drop]
                self.base += drop
            return out
        if sd <= p.trig or self.driven < self.quiet_until or not self.checks:
            return out
        old = [c for c in self.checks if self.driven - c[1] >= p.back] or self.checks[:1]
        step, _, xy, heading, scale = old[-1]
        kw = dict(n=p.rescue, nmax=0, rescue=0, p0=25.0, h0=8.0)
        if scale is not None:
            kw.update(scale0=scale, sscale=.02)
        f = MapFilter(self.M, xy, heading, replace(p, **kw), seed=self.seed * 100 + 57 + len(self.rescues))
        self.job = [f, step]
        return self._replay(out)

    def _replay(self, out):
        """Feed the replay filter some more of the recorded odometry; when it has caught up, decide."""
        p = self.p
        f, at = self.job
        f.M = self.M
        done = f.updates
        while at < self.count and not (p.pace and f.updates - done >= p.pace):
            f.step(*self.history[at - self.base])
            at += 1
        if at < self.count:
            self.job[1] = at
            return out
        self.job = None
        ok = f.sd < p.accept and f.fit >= max(m.fit for m in self.filters) - .5
        self.rescues.append((self.count, bool(ok), float(f.sd)))
        self.quiet_until = self.driven + (1000 if ok else 400)
        if not ok:
            return out
        for m in self.filters:
            m.adopt(f)
        return f.est[0], f.est[1], f.eh, f.sd, f.fit
