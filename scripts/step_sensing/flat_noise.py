"""How big is the apparent floor-height error on FLAT ground while walking?
That noise floor sets the smallest step a sensor can flag without false stops."""
import json, sys
import numpy as np
from multiprocessing import Pool
import experiment as E, sensors as S

CONFIGS = {
    "head_0":    lambda: [S.head_tof(0)],
    "head_30":   lambda: [S.head_tof(30)],
    "chest_45":  lambda: [S.chest_tof(45)],
    "chest_30":  lambda: [S.chest_tof(30)],
    "foot_20":   lambda: [S.foot_tof("left", 20), S.foot_tof("right", 20)],
    "foot_20_nogate": lambda: [S.foot_tof("left", 20, only_in_stance=False), S.foot_tof("right", 20, only_in_stance=False)],
    "depth_35":  lambda: [S.depth_cam()],
}
MODES = {"naive": dict(est_mode="naive", att_bias=0, att_noise=0),
         "fk_ideal": dict(est_mode="fk", att_bias=0, att_noise=0),
         "fk_real": dict(est_mode="fk", att_bias=1.0, att_noise=0.3)}

def job(a):
    cfg, mode, vx, seed = a
    r = E.run_episode(("flat",), CONFIGS[cfg](), vx=vx, reaction="none", seed=seed, T=10,
                      record=True, **MODES[mode])
    hs = []; per_frame_max = []
    for fr in r["log"]:
        P = np.array(fr["est"])
        c = np.isfinite(P[:, 2]) & (np.abs(P[:, 1]) < 0.08) & (P[:, 0] > 0) & (P[:, 0] < 0.45)
        if c.any():
            hs.extend(P[c, 2].tolist())
            per_frame_max.append(float(np.max(np.abs(P[c, 2]))))
    return dict(cfg=cfg, mode=mode, vx=vx, seed=seed, fell=r["fell"], hs=hs, pfm=per_frame_max,
                nzones=int(np.mean([np.sum((np.abs(np.array(f["est"])[:,1])<0.08)&(np.array(f["est"])[:,0]>0)&(np.array(f["est"])[:,0]<0.45)) for f in r["log"]])) if r["log"] else 0)

if __name__ == "__main__":
    jobs = [(c, m, vx, s) for c in CONFIGS for m in MODES for vx in (0.0, 0.25, 0.4) for s in range(3)]
    with Pool(4) as p:
        res = p.map(job, jobs)
    rows = {}
    for r in res:
        k = (r["cfg"], r["mode"], r["vx"])
        rows.setdefault(k, dict(hs=[], pfm=[], nz=[], fell=0))
        rows[k]["hs"] += r["hs"]; rows[k]["pfm"] += r["pfm"]; rows[k]["nz"].append(r["nzones"]); rows[k]["fell"] += r["fell"]
    summary = []
    for (c, m, vx), v in rows.items():
        h = np.array(v["hs"]) * 1000; pf = np.array(v["pfm"]) * 1000
        row = dict(cfg=c, mode=m, vx=vx, n=len(h), zones_in_corridor=float(np.mean(v["nz"])),
                   p1=float(np.percentile(h, 1)) if len(h) else None, p99=float(np.percentile(h, 99)) if len(h) else None,
                   std=float(np.std(h)) if len(h) else None,
                   frame_max_p99=float(np.percentile(pf, 99)) if len(pf) else None,
                   frame_max_max=float(np.max(pf)) if len(pf) else None, fell=v["fell"])
        summary.append(row)
        print(f"{c:16s} {m:8s} cmd={vx:.2f} zones={row['zones_in_corridor']:.0f} "
              f"h[mm] p1={row['p1'] if row['p1'] is None else round(row['p1'],1)} p99={row['p99'] if row['p99'] is None else round(row['p99'],1)} "
              f"std={row['std'] if row['std'] is None else round(row['std'],1)} max|h|/frame p99={row['frame_max_p99'] if row['frame_max_p99'] is None else round(row['frame_max_p99'],1)} max={row['frame_max_max'] if row['frame_max_max'] is None else round(row['frame_max_max'],1)} fell={v['fell']}")
    json.dump(summary, open("out/flat_noise.json", "w"), indent=1)
