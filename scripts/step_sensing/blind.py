"""Baseline: walk blind (no sensor) toward a step down / step up. How high a
step can the deployed policy survive without seeing it?"""
import sys, json, itertools
import numpy as np
from multiprocessing import Pool
import world

ONNX = "/home/user/velstand.onnx"

def run(args):
    kind, h, vx, seed = args
    rng = np.random.default_rng(seed)
    x_edge = 0.45 + rng.uniform(0, 0.1)
    boxes, g = (world.terrain_drop if kind == "drop" else world.terrain_up)(h, x_edge)
    duck = world.Duck(boxes, g, ONNX, seed=seed)
    fell = False; t_fall = None; maxx = -9
    for i in range(int(14 / 0.02)):
        duck.set_cmd(vx, 0, world.heading_hold(duck))
        duck.step()
        maxx = max(maxx, duck.trunk_pos()[0])
        if duck.fallen():
            fell = True; t_fall = duck.t; break
    return dict(kind=kind, h=h, vx=vx, seed=seed, fell=fell, t_fall=t_fall,
                crossed=bool(maxx > x_edge + 0.08), maxx=float(maxx), x_edge=x_edge)

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    jobs = [("drop", h, vx, s) for h in [0.01, 0.02, 0.03, 0.04, 0.05, 0.08] for vx in [0.25, 0.4] for s in range(N)]
    jobs += [("up", h, vx, s) for h in [0.01, 0.02, 0.03, 0.04] for vx in [0.25, 0.4] for s in range(N)]
    with Pool(4) as p:
        res = p.map(run, jobs)
    json.dump(res, open("out/blind.json", "w"), indent=1)
    for (k, h, vx), grp in itertools.groupby(res, key=lambda r: (r["kind"], r["h"], r["vx"])):
        grp = list(grp)
        print(f"{k:4s} h={h*100:.0f}cm cmd={vx}: fell {sum(r['fell'] for r in grp)}/{len(grp)}  crossed {sum(r['crossed'] for r in grp)}/{len(grp)}")
