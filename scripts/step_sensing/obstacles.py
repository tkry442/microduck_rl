"""Follow-up: where should several ToFs point to handle steps AND obstacles?

Obstacles are static boxes in or near the walking path. Each frame, every zone
point (estimated, IMU+FK compensated) that sits 1.5-30 cm above the stance
ground counts as "something sticking up" (an obstacle or a step up); points
1.5 cm or more BELOW it are a drop. Reaction:
  stop  : slow to 0.25 when anything is in the path within 45 cm, stop at 15 cm
  avoid : the same slow-down, but at 45 cm turn 45 deg toward the side with
          fewer points, then keep walking; stop if still blocked at 15 cm
Success = no robot contact with an obstacle and no fall (and, for 'avoid',
getting past it).
"""
import json, sys
import numpy as np
import mujoco
from multiprocessing import Pool
import world, sensors as S

ONNX = "/home/user/velstand.onnx"
HW = 0.10          # half width of the path the body sweeps (+ margin)

# (name, boxes as (center, half-size)); obstacle front face at x = 0.6
SCEN = {
    "wall":       [((0.65, 0.00, 0.06), (0.05, 0.20, 0.06))],       # 12 cm tall, 40 cm wide
    "pole":       [((0.61, 0.00, 0.15), (0.01, 0.01, 0.15))],       # 2 cm square pole
    "pole_side":  [((0.61, 0.06, 0.15), (0.01, 0.01, 0.15))],       # pole in front of one foot
    "low_box":    [((0.65, 0.00, 0.015), (0.05, 0.05, 0.015))],     # 3 cm block
    "shelf":      [((0.70, 0.00, 0.26), (0.10, 0.30, 0.02))],       # overhang 24-28 cm up (head height)
    "box_beside": [((0.65, 0.16, 0.06), (0.05, 0.05, 0.06))],       # off the path: must NOT stop
    "drop":       None,                                             # 5 cm ledge, for reference
    "flat":       [],
}


def configs():
    return {
        "none": [],
        "chest45": [S.chest_tof(45)],
        "chest45+head0": [S.chest_tof(45), S.head_tof(0)],
        "chest45+chest10": [S.chest_tof(45), S.SensorSpec("chest_fwd", "trunk_base", (0.042, 0.0, 0.125), 10.0)],
        "chest45+side2": [S.chest_tof(45),
                          S.SensorSpec("chest_side_L", "trunk_base", (0.035, 0.03, 0.125), 10.0, yaw_deg=40.0),
                          S.SensorSpec("chest_side_R", "trunk_base", (0.035, -0.03, 0.125), 10.0, yaw_deg=-40.0)],
        "chest45+chest10+head0": [S.chest_tof(45), S.SensorSpec("chest_fwd", "trunk_base", (0.042, 0.0, 0.125), 10.0), S.head_tof(0)],
        "chest45+head0+side2": [S.chest_tof(45), S.head_tof(0),
                                S.SensorSpec("chest_side_L", "trunk_base", (0.035, 0.03, 0.125), 10.0, yaw_deg=40.0),
                                S.SensorSpec("chest_side_R", "trunk_base", (0.035, -0.03, 0.125), 10.0, yaw_deg=-40.0)],
    }


def run(cfg, scen, mode, seed, T=20.0):
    rng = np.random.default_rng(seed)
    if scen == "drop":
        boxes, g = world.terrain_drop(0.05, 0.6)
    else:
        boxes, g = list(SCEN[scen]), 0.0
    duck = world.Duck(boxes, g, ONNX, seed=seed)
    m, d = duck.model, duck.data
    obst = {i for i in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("terrain_")}
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    duck.set_cmd(0, 0, 0)
    for _ in range(50):
        duck.step()
    sens = [S.Sensor(sp, duck, rng=np.random.default_rng(seed * 100 + k)) for k, sp in enumerate(configs()[cfg])]
    for s_ in sens:
        s_.next_t = duck.t + rng.uniform(0, s_.period)
    est = S.EstErr(0.25, 0.3, rng=np.random.default_rng(seed + 999))
    target_yaw = 0.0
    vx = 0.4
    stopped = turned = False
    hit = fell = False
    streak = {}
    first = None
    pending = []
    last_block = -9.0
    for i in range(int(T / 0.02)):
        for s_ in sens:
            if s_.due(duck.t):
                pending.append((duck.t + 1.0 / s_.s.hz, s_, s_.capture(est)))
        ready = [p for p in pending if p[0] <= duck.t + 1e-9]
        pending = [p for p in pending if p[0] > duck.t + 1e-9]
        for _, s_, f in ready:
            if not f["ok"]:
                continue
            P = f["est"]
            fin = np.isfinite(P[:, 2])
            fwd, lat, h = P[:, 0], P[:, 1], P[:, 2]
            floor_view = s_.s.pitch_down_deg >= 30      # the steep chest ToF owns steps and drops
            up_T = 0.015 if floor_view else 0.025          # forward-looking ToFs: only clear obstacles
            dropz = fin & (h < -0.02) & (fwd > 0) & (fwd < 0.6) & (np.abs(lat) < HW) & floor_view
            bad = fin & (h > up_T) & (h < 0.30) & (fwd > 0) & (fwd < 0.6)
            inpath = bad & (np.abs(lat) < HW)
            if dropz.sum() >= 2:
                dd = float(np.min(fwd[dropz]))
                if dd < 0.45:
                    vx = min(vx, 0.25)
                if dd < 0.15:
                    stopped = True                         # a drop is never walked around blindly: stop
            n = int(inpath.sum())
            streak[s_.s.name] = streak.get(s_.s.name, 0) + 1 if n >= 2 else 0
            if streak[s_.s.name] >= 2:
                dist = float(np.min(fwd[inpath]))
                if first is None:
                    first = dict(t=duck.t, dist=dist, sensor=s_.s.name)
                last_block = duck.t
                if mode == "avoid" and not turned and dist < 0.6:
                    if True:
                        # pick the side with fewer obstacle points in a wide band
                        wide = bad & (np.abs(lat) < 0.35)
                        left = int(np.sum(wide & (lat > 0)))
                        right = int(np.sum(wide & (lat < 0)))
                        target_yaw = duck.yaw() + (np.radians(60) if left <= right else -np.radians(60))
                        turned = True
                if dist < 0.45:
                    vx = min(vx, 0.25)
                    if mode == "avoid":
                        pass
                    elif mode == "stop" and dist < 0.15:
                        stopped = True
                if mode == "avoid" and turned and dist < 0.10:
                    stopped = True
        if mode == "avoid" and turned and not stopped and duck.t - last_block > 0.3:
            vx = 0.4                                   # path ahead is clear again
            if duck.t - last_block > 2.5:
                target_yaw = 0.0                       # then turn back to the old heading
        duck.set_cmd(0.0 if stopped else vx, 0, world.heading_hold(duck, target_yaw, limit=0.8))
        duck.step()
        for c in range(d.ncon):
            con = d.contact[c]
            if (con.geom1 in obst and con.geom2 not in obst and con.geom2 != floor) or \
               (con.geom2 in obst and con.geom1 not in obst and con.geom1 != floor):
                # contact with the box/platform; for 'drop' the platform is the floor itself
                if scen != "drop":
                    hit = True
        if duck.fallen():
            fell = True
            break
    p = duck.trunk_pos()
    lf, rf = duck.feet()
    passed = bool(p[0] > 0.8)
    off_ledge = bool(scen == "drop" and max(lf[0], rf[0]) + 0.035 > 0.62)
    return dict(cfg=cfg, scen=scen, mode=mode, seed=seed, hit=hit, fell=fell, stopped=stopped,
                turned=turned, passed=passed, off_ledge=off_ledge, first=first, end=p.tolist())


def job(a):
    return run(*a)


if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    cfgs = sys.argv[2].split(",") if len(sys.argv) > 2 else list(configs())
    jobs = [(c, s, mo, k) for c in cfgs for s in SCEN for mo in ("stop", "avoid") for k in range(seeds)]
    with Pool(4) as p:
        res = p.map(job, jobs, chunksize=1)
    json.dump(res, open(f"out/obstacles_{len(cfgs)}.json", "w"))
    for mo in ("stop", "avoid"):
        print("=====", mo)
        for c in cfgs:
            line = []
            for s in SCEN:
                g = [r for r in res if r["cfg"] == c and r["scen"] == s and r["mode"] == mo]
                if s in ("flat", "box_beside"):
                    line.append(f"{s}:stop{sum(r['stopped'] or r['turned'] for r in g)}")
                elif s == "drop":
                    line.append(f"{s}:ok{sum(not r['off_ledge'] and not r['fell'] for r in g)}")
                else:
                    ok = sum((not r['hit']) and (not r['fell']) for r in g)
                    extra = f"/past{sum(r['passed'] and not r['hit'] for r in g)}" if mo == "avoid" else ""
                    line.append(f"{s}:ok{ok}{extra}")
            print(f"{c:22s}", " ".join(line), f"(n={seeds})")
