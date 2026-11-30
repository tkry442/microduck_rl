"""Pick ONE detector setting per sensor on the calibrated (fkcal) recordings,
report stop-in-time / false-stop per sensor x noise, and the same setting on
the naive (no sway compensation) and uncalibrated recordings."""
import json, itertools, sys
import numpy as np
import sweep

GRID = []
for T_up, T_down in [(0.010, 0.015), (0.0125, 0.02), (0.015, 0.02), (0.015, 0.025)]:
    for confirm in (2, 3):
        for bin_m in (0.04, 0.08):
            GRID.append(dict(T_up=T_up, T_down=T_down, confirm=confirm, bin_m=bin_m))
    for n_min in (6, 12):
        GRID.append(dict(map=True, T_up=T_up, T_down=T_down, n_min=n_min, cell=0.04))

def evaluate(eps):
    out = []
    for kw in GRID:
        for key, d in sweep.score(eps, kw).items():
            out.append(dict(kw=kw, key=list(key), haz=d["haz_ok"] / max(1, d["haz"]),
                            false=d["false"] / max(1, d["safe"]), nhaz=d["haz"], nsafe=d["safe"],
                            per={str(k): [int(v[0]), int(v[1])] for k, v in d["per"].items()}))
    return out

if __name__ == "__main__":
    names = sys.argv[1].split(",")
    res = {}
    for n in names:
        eps = sweep.load(f"out/rec/{n}_*_fkcal_*.pkl")
        r = evaluate(eps)
        # choose setting by the TYPICAL-noise result, penalise false stops x2
        typ = [x for x in r if x["key"][1] is False]
        best = max(typ, key=lambda x: (x["haz"] - 2 * x["false"], -x["kw"].get("T_up", 0)))
        res[n] = dict(best=best["kw"], rows=[x for x in r if x["kw"] == best["kw"]])
        for x in res[n]["rows"]:
            print(n, "pess" if x["key"][1] else "typ ", best["kw"], f"stop-in-time {x['haz']*100:.0f}% ({x['nhaz']})  false-stop {x['false']*100:.0f}% ({x['nsafe']})")
            print("     ", x["per"])
        for mode in ("naive", "fk"):
            eps2 = sweep.load(f"out/rec/{n}_t_{mode}_*.pkl")
            if eps2:
                for key, d in sweep.score(eps2, best["kw"]).items():
                    print(n, mode, f"stop-in-time {d['haz_ok']/max(1,d['haz'])*100:.0f}%  false-stop {d['false']/max(1,d['safe'])*100:.0f}%", {str(k): int(v[0]) for k, v in d['per'].items()})
                    res[n][mode] = dict(haz=d['haz_ok']/max(1,d['haz']), false=d['false']/max(1,d['safe']),
                                        per={str(k): [int(v[0]), int(v[1])] for k, v in d["per"].items()})
    json.dump(res, open(f"out/final_{'_'.join(names)}.json", "w"), indent=1)
    sets = {}
    try:
        sets = json.load(open("out/det_settings.json"))
    except Exception:
        pass
    for n in names:
        kw = dict(res[n]["best"])
        sets[n] = kw
    json.dump(sets, open("out/det_settings.json", "w"), indent=1)
