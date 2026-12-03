"""Main matrix: sensor x terrain x noise, walk at full speed, stop on hazard."""
import json, sys, itertools
import numpy as np
from multiprocessing import Pool
import experiment as E, sensors as S

def cfg(name, pess):
    kw = dict(S.PESSIMISTIC) if pess else {}
    head = None
    if name == "chest_45":   sp = [S.chest_tof(45, **kw)]
    elif name == "chest_30": sp = [S.chest_tof(30, **kw)]
    elif name == "head_30":  sp = [S.head_tof(30, **kw)]
    elif name == "head_look": sp = [S.head_tof(0, **kw)]; head = [0.0, 0.6, 0.0, 0.0]
    elif name == "foot_20":  sp = [S.foot_tof("left", 20, **kw), S.foot_tof("right", 20, **kw)]
    elif name == "depth_35":
        dk = dict(noise_abs=0.006, noise_rel=0.02, zone_bias=0.005) if pess else {}
        sp = [S.depth_cam(**dk)]
    return sp, head

MPB = {"depth_35": 12}

DET = {}   # per-sensor detector settings, filled from the sweep (det_settings.json)

def job(a):
    name, pess, terrain, seed, est_mode = a
    sp, head = cfg(name, pess)
    det = dict(DET.get(name, {}))
    if det.get("map"):
        if name.startswith("depth"):
            det["n_min"] = det.get("n_min", 6) * 10
    else:
        det.setdefault("min_per_bin", MPB.get(name, 2))
    bias = {"fk": 1.0, "fkcal": 0.25, "naive": 0.0}[est_mode]
    r = E.run_episode(terrain, sp, vx=0.4, reaction="stop", seed=seed, T=12, head=head,
                      est_mode="naive" if est_mode == "naive" else "fk", att_bias=bias, att_noise=0.3,
                      det_kw=det, react_dist=0.15)
    r["est_mode"] = est_mode
    r.update(cfg=name, pess=pess)
    return r

TERRAINS = [("flat",), ("bumpy", 0.005), ("bumpy", 0.01), ("bumpy", 0.015), ("bumpy", 0.02),
            ("drop", 0.02), ("drop", 0.03), ("drop", 0.05), ("drop", 0.08), ("up", 0.015), ("up", 0.02), ("up", 0.03)]

def summarize(res, keys=("cfg", "pess", "est_mode")):
    out = []
    groups = {}
    for r in res:
        groups.setdefault(tuple(r[k] for k in keys) + (tuple(r["terrain"]),), []).append(r)
    for k, g in sorted(groups.items(), key=lambda kv: str(kv[0])):
        t = k[-1]
        n = len(g)
        fell = sum(r["fell"] for r in g)
        if t[0] == "flat" or (t[0] == "bumpy" and t[1] <= 0.01) or (t[0] == "drop" and t[1] <= 0.02):
            false_stop = sum(r["stopped"] for r in g)
            out.append((k, f"false_stop {false_stop}/{n} fell {fell}/{n}"))
        else:
            ok = sum((not r["fell"]) and (not r["crossed"]) for r in g)
            det = [r["first_confirm"]["true_gap"] for r in g if r["first_confirm"]]
            lead = f"lead p10/med {np.percentile(det,10)*100:.0f}/{np.median(det)*100:.0f}cm" if det else "never detected"
            out.append((k, f"safe-stop {ok}/{n} fell {fell}/{n} detected {len(det)}/{n} {lead} gap_end med {np.median([r['final_gap'] for r in g])*100:.0f}cm"))
    return out

if __name__ == "__main__":
    import os
    if os.path.exists("out/det_settings.json"):
        DET.update(json.load(open("out/det_settings.json")))
    names = sys.argv[1].split(",")
    seeds = int(sys.argv[2])
    tag = sys.argv[3]
    modes = sys.argv[4].split(",") if len(sys.argv) > 4 else ["fk"]
    pess_opts = [False, True] if (len(sys.argv) <= 5 or sys.argv[5] == "both") else [sys.argv[5] == "pess"]
    jobs = [(n, p, t, s, m) for n in names for p in pess_opts for t in TERRAINS for s in range(seeds) for m in modes]
    with Pool(4) as p:
        res = p.map(job, jobs, chunksize=1)
    json.dump(res, open(f"out/closed_{tag}.json", "w"))
    for k, line in summarize(res):
        print(k, line)
