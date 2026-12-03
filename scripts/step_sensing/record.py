"""Record sensor frames while walking blind toward each terrain (no reaction),
so detector settings can be swept offline without re-simulating."""
import os, sys, pickle
import numpy as np
from multiprocessing import Pool
import experiment as E, sensors as S, world
from closed_loop import cfg

TERRAINS = [("flat",), ("bumpy", 0.005), ("bumpy", 0.01), ("bumpy", 0.015), ("bumpy", 0.02),
            ("drop", 0.02), ("drop", 0.03), ("drop", 0.05), ("drop", 0.08),
            ("up", 0.01), ("up", 0.015), ("up", 0.02), ("up", 0.03)]

def job(a):
    name, pess, terrain, seed, est_mode = a
    out = f"out/rec/{name}_{'p' if pess else 't'}_{est_mode}_{terrain[0]}{terrain[1] if len(terrain)>1 else ''}_{seed}.pkl"
    if os.path.exists(out):
        return out
    specs, head = cfg(name, pess)
    rng = np.random.default_rng(seed)
    xe = 0.55 + rng.uniform(0, 0.1)
    kind = terrain[0]
    boxes, g = {"flat": lambda: world.terrain_flat(),
                "drop": lambda: world.terrain_drop(terrain[1], xe),
                "up": lambda: world.terrain_up(terrain[1], xe),
                "bumpy": lambda: world.terrain_bumpy(terrain[1], seed=seed, x_start=xe)}[kind]()
    duck = world.Duck(boxes, g, E.ONNX, seed=seed)
    duck.set_cmd(0, 0, 0, head=head)
    for _ in range(50):
        duck.step()
    sens = [S.Sensor(sp, duck, rng=np.random.default_rng(seed * 100 + k)) for k, sp in enumerate(specs)]
    for s_ in sens:
        s_.next_t = duck.t + rng.uniform(0, s_.period)
    bias = {"fk": 1.0, "fkcal": 0.25, "naive": 0.0, "ideal": 0.0}[est_mode]
    noise = {"fk": 0.3, "fkcal": 0.3, "naive": 0.0, "ideal": 0.0}[est_mode]
    est = S.EstErr(bias, noise, rng=np.random.default_rng(seed + 999),
                   mode="naive" if est_mode == "naive" else "fk")
    frames = []
    T_end = 9.0 if kind != "flat" and not (kind == "bumpy" and terrain[1] <= 0.01) else 12.0
    fell = False
    while duck.t < T_end:
        for k, s_ in enumerate(sens):
            if s_.due(duck.t):
                f = s_.capture(est)
                P = f["est"]
                keep = np.isfinite(P[:, 2]) & (np.abs(P[:, 1]) < 0.1) & (P[:, 0] < 0.7)
                if len(P) > 200:
                    P = P[keep]
                lf, rf = duck.feet()
                toe = max(lf[0], rf[0]) + 0.035
                frames.append(dict(t=duck.t, k=k, ok=f["ok"], est=P.astype(np.float32),
                                   sensor_est=f["sensor_est"].astype(np.float32),
                                   stance_xy=f["stance_xy"], yaw=f["yaw"],
                                   gap=(xe - toe) if kind != "flat" else None, hz=s_.s.hz))
        duck.set_cmd(0.4, 0, world.heading_hold(duck), head=head)
        duck.step()
        if duck.fallen():
            fell = True
            break
        if kind in ("drop", "up") and max(duck.feet()[0][0], duck.feet()[1][0]) > xe + 0.1:
            break
    pickle.dump(dict(name=name, pess=pess, terrain=terrain, seed=seed, est_mode=est_mode,
                     xe=xe, frames=frames, fell=fell, nsens=len(sens)), open(out, "wb"))
    return out

if __name__ == "__main__":
    os.makedirs("out/rec", exist_ok=True)
    names = sys.argv[1].split(","); seeds = int(sys.argv[2]); modes = sys.argv[3].split(",")
    pess = [False, True] if len(sys.argv) <= 4 else [sys.argv[4] == "pess"]
    jobs = [(n, p, t, s, m) for n in names for p in pess for t in TERRAINS for s in range(seeds) for m in modes]
    with Pool(4) as p:
        for i, r in enumerate(p.imap_unordered(job, jobs)):
            if i % 50 == 0:
                print(i, len(jobs), flush=True)
