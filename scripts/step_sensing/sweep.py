"""Offline detector evaluation on recorded frames (record.py).

For every episode: replay the frames through the Detector with one frame of
latency, remember confirmed hazards in the world, and find when a stop would
have been commanded (hazard closer than react_dist). Then:
  hazard terrain -> success if at that moment the toe was still >= MARGIN
                    before the edge (the policy needs <= 4.1 cm to stop from
                    full speed, measured);
  safe terrain   -> false stop if a stop was commanded at all.
"""
import glob, pickle, sys, itertools, json
import numpy as np
from experiment import Detector, MapDetector

MARGIN = 0.05
SHOULD_STOP = lambda t: (t[0] == "drop" and t[1] >= 0.03) or (t[0] == "up" and t[1] >= 0.015) or (t[0] == "bumpy" and t[1] >= 0.015)
SAFE = lambda t: t[0] == "flat" or (t[0] == "bumpy" and t[1] <= 0.01)

def replay(ep, det_kw, react_dist=0.30):
    det_kw = dict(det_kw)
    use_map = det_kw.pop("map", False)
    if use_map:
        if ep["name"].startswith("depth"):
            det_kw["n_min"] = det_kw.get("n_min", 6) * 10
        det = MapDetector(**det_kw)
    else:
        det_kw.setdefault("min_per_bin", 12 if ep["name"].startswith("depth") else 2)
        det = Detector(**det_kw)
    hazards = []
    frames = sorted(ep["frames"], key=lambda f: f["t"] + 1.0 / f["hz"])
    for f in frames:
        f2 = dict(f)
        r = det.frame(f"s{f['k']}", f2, k_min=det_kw.get("min_per_bin"))
        if r is not None and r["confirmed"]:
            yaw = f["yaw"]
            hazards.append(f["stance_xy"] + r["dist"] * np.array([np.cos(yaw), np.sin(yaw)]))
        if hazards:
            yaw = f["yaw"]
            hd = np.array([np.cos(yaw), np.sin(yaw)])
            near = min(float((h - f["stance_xy"]) @ hd) for h in hazards)
            if near < react_dist:
                # the stop is commanded when this frame is delivered: use the
                # gap at delivery time (next frames' gap ~ same instant)
                return dict(stop=True, gap=f["gap"], t=f["t"])
    return dict(stop=False, gap=None, t=None)

def load(pattern):
    eps = []
    for fn in glob.glob(pattern):
        ep = pickle.load(open(fn, "rb"))
        for f in ep["frames"]:
            f["est"] = f["est"].astype(np.float64)
            f["sensor_est"] = f["sensor_est"].astype(np.float64)
        eps.append(ep)
    return eps

def score(eps, det_kw):
    rows = {}
    for ep in eps:
        t = tuple(ep["terrain"])
        r = replay(ep, det_kw)
        key = (ep["name"], ep["pess"], ep["est_mode"])
        d = rows.setdefault(key, dict(haz=0, haz_ok=0, safe=0, false=0, per={}))
        p = d["per"].setdefault(t, [0, 0])
        p[1] += 1
        if SHOULD_STOP(t):
            d["haz"] += 1
            ok = r["stop"] and r["gap"] is not None and r["gap"] >= MARGIN
            d["haz_ok"] += ok; p[0] += ok
        elif SAFE(t):
            d["safe"] += 1
            d["false"] += r["stop"]; p[0] += r["stop"]
        else:
            p[0] += r["stop"]
    return rows

if __name__ == "__main__":
    eps = load(sys.argv[1] if len(sys.argv) > 1 else "out/rec/*.pkl")
    print(len(eps), "episodes")
    grid = dict(T_up=[0.010, 0.0125, 0.015], T_down=[0.015, 0.02, 0.025], confirm=[2, 3], bin_m=[0.04, 0.08])
    results = []
    for vals in itertools.product(*grid.values()):
        kw = dict(zip(grid.keys(), vals))
        rows = score(eps, kw)
        for key, d in rows.items():
            results.append(dict(kw=kw, key=key, haz_rate=d["haz_ok"] / max(1, d["haz"]),
                                false_rate=d["false"] / max(1, d["safe"]),
                                per={str(k): v for k, v in d["per"].items()}))
    json.dump(results, open("out/sweep.json", "w"))
    # best per sensor config: maximise haz_rate - 2*false_rate
    keys = sorted(set(r["key"] for r in results))
    for key in keys:
        rs = [r for r in results if r["key"] == key]
        best = max(rs, key=lambda r: r["haz_rate"] - 2 * r["false_rate"])
        print(key, "best", best["kw"], f"stop-in-time {best['haz_rate']*100:.0f}%  false-stop {best['false_rate']*100:.0f}%")
        print("    per terrain (stops/n):", best["per"])
