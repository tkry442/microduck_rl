"""Closed-loop step-sensing episodes: walk toward terrain, sense, detect, react.

One episode = settle 1 s, walk forward with heading hold, sensors running at
their own rates, a detector on each frame, and a reaction (none / stop / slow).
"""
from __future__ import annotations

import numpy as np

import sensors as S
import world

ONNX = "/home/user/velstand.onnx"


class Detector:
    """Flags a hazard when the floor in the walking corridor ahead sits above
    or below the ground the stance foot is on.

    Corridor zones are binned by forward distance (bin_m); a bin needs at least
    min_per_bin zones and its MEDIAN height is compared to the thresholds, so
    single noisy zones cannot trigger it and a dense sensor (depth camera)
    averages its noise down. A frame is flagged when any bin is out of band;
    a hazard is confirmed after `confirm` consecutive flagged frames.
    """

    def __init__(self, T_down=0.02, T_up=0.015, d_max=0.45, half_width=0.08,
                 bin_m=0.04, min_per_bin=2, confirm=2, d_min=0.0):
        self.T_down, self.T_up, self.d_max, self.hw = T_down, T_up, d_max, half_width
        self.bin_m, self.min_per_bin, self.confirm, self.d_min = bin_m, min_per_bin, confirm, d_min
        self.streak = {}

    def frame(self, name, f, k_min=None):
        mpb = k_min or self.min_per_bin
        if not f["ok"]:
            return None
        P = f["est"].copy()
        sx, sy, sz = f["sensor_est"]
        # a ray that lands BELOW the stance ground passed the edge where it
        # crossed the stance-ground plane: use that crossing as its distance,
        # so a deep drop is seen as near even when the lower floor is far.
        below = np.isfinite(P[:, 2]) & (P[:, 2] < -self.T_down) & (sz > 0)
        if below.any():
            frac = sz / (sz - P[below, 2])
            P[below, 0] = sx + (P[below, 0] - sx) * frac
            P[below, 1] = sy + (P[below, 1] - sy) * frac
        fwd, lat, h = P[:, 0], P[:, 1], P[:, 2]
        fin = np.isfinite(h)
        corr = fin & (np.abs(lat) < self.hw) & (fwd > self.d_min) & (fwd < self.d_max)
        best = None
        if corr.any():
            b = np.floor((fwd[corr] - self.d_min) / self.bin_m).astype(int)
            hc = h[corr]
            for k in np.unique(b):
                sel = b == k
                if sel.sum() < mpb:
                    continue
                med = float(np.median(hc[sel]))
                if med < -self.T_down or med > self.T_up:
                    dist = self.d_min + k * self.bin_m
                    if best is None or dist < best[0]:
                        best = (dist, "down" if med < 0 else "up", med)
        flagged = best is not None
        self.streak[name] = self.streak.get(name, 0) + 1 if flagged else 0
        dist, kind, hh = best if flagged else (None, None, None)
        return dict(flagged=flagged, confirmed=self.streak[name] >= self.confirm,
                    dist=dist, kind=kind, h=hh, n=0)


class MapDetector:
    """Temporal fusion: every zone of every frame is dropped into a small
    world-fixed grid (cell x cell metres, positions from leg odometry + IMU
    heading) and averaged. A ToF at 15 Hz sees each patch of floor 10-30 times
    on the approach, so the cell mean has a fraction of one zone's noise.
    A cell is a hazard when it has >= n_min samples and its mean height is out
    of band."""

    def __init__(self, T_down=0.02, T_up=0.015, d_max=0.45, half_width=0.08, cell=0.03,
                 n_min=6, min_per_bin=None, confirm=1, bin_m=None):
        self.T_down, self.T_up, self.d_max, self.hw, self.cell, self.n_min = T_down, T_up, d_max, half_width, cell, n_min
        self.sum = {}
        self.cnt = {}

    def frame(self, name, f, k_min=None):
        if not f["ok"]:
            return None
        P = f["est"].copy()
        sx, sy, sz = f["sensor_est"]
        T_down = self.T_down
        below = np.isfinite(P[:, 2]) & (P[:, 2] < -T_down) & (sz > 0)
        if below.any():
            frac = sz / (sz - P[below, 2])
            P[below, 0] = sx + (P[below, 0] - sx) * frac
            P[below, 1] = sy + (P[below, 1] - sy) * frac
        fin = np.isfinite(P[:, 2]) & (np.abs(P[:, 1]) < self.hw) & (P[:, 0] > -0.05) & (P[:, 0] < self.d_max + 0.1)
        yaw = f["yaw"]
        c, s = np.cos(yaw), np.sin(yaw)
        wx = f["stance_xy"][0] + P[fin, 0] * c - P[fin, 1] * s
        wy = f["stance_xy"][1] + P[fin, 0] * s + P[fin, 1] * c
        ix = np.floor(wx / self.cell).astype(int)
        iy = np.floor(wy / (2 * self.hw)).astype(int)
        for a, b, h in zip(ix, iy, P[fin, 2]):
            k = (a, b)
            self.sum[k] = self.sum.get(k, 0.0) + h
            self.cnt[k] = self.cnt.get(k, 0) + 1
        best = None
        for k, n in self.cnt.items():
            if n < self.n_min:
                continue
            m = self.sum[k] / n
            if m < -self.T_down or m > self.T_up:
                cx = (k[0] + 0.5) * self.cell
                cy = (k[1] + 0.5) * 2 * self.hw
                fwd = (cx - f["stance_xy"][0]) * c + (cy - f["stance_xy"][1]) * s
                lat = -(cx - f["stance_xy"][0]) * s + (cy - f["stance_xy"][1]) * c
                if fwd < 0 or fwd > self.d_max or abs(lat) > 2 * self.hw:
                    continue
                if best is None or fwd < best[0]:
                    best = (fwd - self.cell / 2, "down" if m < 0 else "up", m)
        flagged = best is not None
        dist, kind, hh = best if flagged else (None, None, None)
        return dict(flagged=flagged, confirmed=flagged, dist=dist, kind=kind, h=hh, n=0)


def run_episode(terrain=("flat",), specs=(), vx=0.4, reaction="stop", seed=0, T=14.0,
                est_mode="fk", att_bias=1.0, att_noise=0.3, head=None, det_kw=None,
                react_dist=0.30, slow_vx=0.25, slow_dist=0.45, edge_jitter=0.1,
                x_edge=0.55, record=False, action_noise=0.0, k_min_by_sensor=None, latency=None,
                det_kw_by_sensor=None):
    latency = latency or {}
    rng = np.random.default_rng(seed)
    kind = terrain[0]
    xe = x_edge + rng.uniform(0, edge_jitter)
    ang = terrain[2] if len(terrain) > 2 else 0.0
    nrm = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
    E = np.array([xe, 0.0])
    if kind == "drop":
        boxes, g = world.terrain_drop(terrain[1], xe, ang)
    elif kind == "up":
        boxes, g = world.terrain_up(terrain[1], xe, ang)
    elif kind == "flat":
        boxes, g = world.terrain_flat()
    elif kind == "bumpy":
        boxes, g = world.terrain_bumpy(terrain[1], seed=seed, x_start=xe)
    else:
        raise ValueError(kind)
    duck = world.Duck(boxes, g, ONNX, seed=seed, action_noise=action_noise)
    duck.set_cmd(0, 0, 0, head=head)
    for _ in range(50):
        duck.step()
    sens = []
    for k, spec in enumerate(specs):
        sens.append(S.Sensor(spec, duck, rng=np.random.default_rng(seed * 100 + k)))
    for s_ in sens:
        s_.next_t = duck.t + rng.uniform(0, s_.period)   # random frame phase
    est = S.EstErr(att_bias, att_noise, rng=np.random.default_rng(seed + 999), mode=est_mode)
    def make_det(kw):
        kw = dict(kw or {})
        return MapDetector(**kw) if kw.pop("map", False) else Detector(**kw)
    det_one = make_det(det_kw)
    dets = {n: make_det(kw) for n, kw in (det_kw_by_sensor or {}).items()}

    def toe_gap():
        """signed distance from the leading toe to the edge line (>0 = before it)"""
        lf, rf = duck.feet()
        yw = duck.yaw()
        hd = np.array([np.cos(yw), np.sin(yw)])
        return min(float((E - (f[:2] + 0.035 * hd)) @ nrm) for f in (lf, rf))
    stopped = False
    cmd = vx
    first_flag = None
    first_confirm = None
    false_confirms = 0
    n_frames = 0
    n_flag_frames = 0
    fell = False
    log = []
    max_toe = -9.0
    min_gap = 9.0
    hazard = kind in ("drop", "up", "bumpy")
    pending = []          # (deliver_t, sensor, frame): a frame is usable one latency after capture
    hazards = []          # remembered hazard points (world xy) = a tiny local map
    for i in range(int(T / 0.02)):
        # --- sensing ---
        for s_ in sens:
            if s_.due(duck.t):
                pending.append((duck.t + latency.get(s_.s.name, 1.0 / s_.s.hz), s_, s_.capture(est)))
        ready = [p for p in pending if p[0] <= duck.t + 1e-9]
        pending = [p for p in pending if p[0] > duck.t + 1e-9]
        for _, s_, f in ready:
            n_frames += 1
            k_min = (k_min_by_sensor or {}).get(s_.s.name)
            r = dets.get(s_.s.name, det_one).frame(s_.s.name, f, k_min=k_min)
            if r is None:
                continue
            true_gap = toe_gap() if hazard else None
            if r["flagged"]:
                n_flag_frames += 1
                if first_flag is None:
                    first_flag = dict(t=duck.t, est_dist=r["dist"], true_gap=true_gap, sensor=s_.s.name)
            if r["confirmed"]:
                if first_confirm is None:
                    first_confirm = dict(t=duck.t, est_dist=r["dist"], true_gap=true_gap,
                                         sensor=s_.s.name, kind=r["kind"], h=r["h"])
                if not hazard:
                    false_confirms += 1
                yaw_f = f["yaw"]
                hazards.append(f["stance_xy"] + r["dist"] * np.array([np.cos(yaw_f), np.sin(yaw_f)]))
            if record:
                log.append(dict(t=duck.t, sensor=s_.s.name, est=f["est"].tolist(), true=f["true"].tolist(),
                                flagged=r["flagged"], confirmed=r["confirmed"], dist=r["dist"],
                                true_gap=true_gap))
        # --- reaction on the remembered hazards ---
        if hazards and reaction != "none":
            lf, rf = duck.feet()
            mid = (lf[:2] + rf[:2]) / 2
            yw = duck.yaw()
            hd = np.array([np.cos(yw), np.sin(yw)])
            ahead = [float((h_ - mid) @ hd) for h_ in hazards]
            near = min(ahead)
            if reaction == "stop" and near < react_dist:
                stopped = True
            elif reaction == "slow":
                if near < slow_dist:
                    cmd = min(cmd, slow_vx)
                if near < react_dist:
                    stopped = True
        v = 0.0 if stopped else cmd
        duck.set_cmd(v, 0, world.heading_hold(duck), head=head)
        duck.step()
        lf, rf = duck.feet()
        max_toe = max(max_toe, lf[0] + 0.035, rf[0] + 0.035)
        if hazard:
            min_gap = min(min_gap, toe_gap())
        if duck.fallen():
            fell = True
            break
    lf, rf = duck.feet()
    out = dict(terrain=list(terrain), seed=seed, vx=vx, reaction=reaction, fell=fell, t_end=duck.t,
               stopped=stopped, first_flag=first_flag, first_confirm=first_confirm,
               false_confirms=false_confirms, n_frames=n_frames, n_flag_frames=n_flag_frames,
               x_edge=xe if hazard else None, max_toe=max_toe,
               crossed=(bool(min_gap < -0.02) if hazard else None),
               final_gap=(min_gap if hazard else None),
               sensors=[s_.s.name for s_ in sens], est_mode=est_mode)
    if record:
        out["log"] = log
    return out
