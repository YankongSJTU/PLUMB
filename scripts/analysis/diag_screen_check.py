# -*- coding: utf-8 -*-
"""Triangle-consistency screening: does it fire on the reported stacks, does it change the rotation-first
solution, and does the held-out error change?

For each stack the edges are built exactly as run_pose.py cmd_solve does (adjacent pairs + long-range edges
k = 2..32 from pairs_g_lr), then three solutions are compared on the held-out edges (pairs_g_lr_val, k = 6/12/24,
ncc >= 0.4):
  rot_noscreen  solve_poses(method="rot", prescreen=False)   -- the production path
  rot_screen    solve_poses(method="rot", prescreen=True)    -- screening as described in the paper
  chain         chain_affine over the adjacent pairs         -- sequential composition
Also compares rot_noscreen with the stored production poses.npz when present, and dumps the per-edge held-out
errors (ring px, drot deg) for the error-distribution figure.

  python diag_screen_check.py --root ~/vesselreg --out ~/vesselreg/paper_ablation/screen_check.json
"""
import sys
import json
import argparse
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vreg import posegraph as PG

STACKS = [  # name, dir (relative to root), start
    ("pancreas", "pancreas", 1),
    ("brainA", "brainA", 1),
    ("liver", "kartasalo/liver", 1),
    ("prostate", "kartasalo/prostate", 1),
]


def to3(M):
    return np.vstack([np.asarray(M, dtype=np.float64), [0.0, 0.0, 1.0]])


def ring_err(Md, Mc, rings=((350.0, 6), (600.0, 6))):
    S = PG._samples(rings)
    return float(np.linalg.norm(S @ to3(Md).T - S @ to3(Mc).T, axis=1).mean())


def build_edges(pairs, lr, ks=(2, 4, 8, 16, 32)):
    edges = {}
    for (i, j), p in pairs.items():
        base = 1.0 if p["lowconf"] == 0 else (0.3 if p["fallback"] in (1, 2) else 0.1)
        conf = float(np.clip(p["ncc"] / 0.6, 0.15, 1.0)) if p["ncc"] > 0 else 0.15
        edges[(i, j)] = (p["M"], base * conf)
    for (i, j), e in lr.items():
        if j - i in ks:
            w = max(e["overlap"], 0.0) * float(np.clip(e["ncc"], 0, 1)) / np.sqrt(max(j - i, 1))
            edges[(i, j)] = (e["M"], w)
    return edges


def heldout(P, val, min_ncc=0.4):
    rows = []
    for (i, j), e in sorted(val.items()):
        if e["ncc"] < min_ncc or i not in P or j not in P:
            continue
        rel = (to3(P[i]) @ np.linalg.inv(to3(P[j])))[:2]
        rows.append({"i": int(i), "j": int(j), "k": int(j - i), "ncc": round(float(e["ncc"]), 4),
                     "ring": round(ring_err(e["M"], rel), 3),
                     "drot": round(float(abs((PG.rot(e["M"]) - PG.rot(rel) + 180.0) % 360.0 - 180.0)), 3)})
    return rows


def summarize(rows):
    out = {}
    for k in sorted({r["k"] for r in rows}):
        a = np.array([r["ring"] for r in rows if r["k"] == k])
        d = np.array([r["drot"] for r in rows if r["k"] == k])
        out["k%d" % k] = {"n": int(len(a)), "med": round(float(np.median(a)), 2), "p90": round(float(np.percentile(a, 90)), 2),
                          "drot_med": round(float(np.median(d)), 2), "drot_p90": round(float(np.percentile(d, 90)), 2)}
    a = np.array([r["ring"] for r in rows]); d = np.array([r["drot"] for r in rows])
    out["all"] = {"n": int(len(a)), "med": round(float(np.median(a)), 2), "p90": round(float(np.percentile(a, 90)), 2),
                  "drot_med": round(float(np.median(d)), 2), "drot_p90": round(float(np.percentile(d, 90)), 2)}
    return out


def max_dp(P, Q):
    ks = sorted(set(P) & set(Q))
    if not ks:
        return None
    return round(float(max(np.abs(np.asarray(P[s]) - np.asarray(Q[s])).max() for s in ks)), 4)


def run(name, d, start, min_ncc=0.4):
    d = Path(d)
    pairs = PG.load_pair_affine(d / "pairs_mc")
    lr = PG.load_edges(d / "pairs_g_lr")
    val = PG.load_edges(d / "pairs_g_lr_val")
    secs = list(range(start, max(max(i, j) for i, j in pairs) + 1))
    ref = secs[len(secs) // 2]
    edges = build_edges(pairs, lr)
    n_lr = len(lr)
    screen_drop, _ = PG.screen_edges(edges)
    zero_w = {k for k, v in edges.items() if not (v[1] > 0)}
    res = {"stack": name, "n_sections": len(secs), "n_edges": len(edges), "n_longrange": n_lr,
           "screen_drop": len(screen_drop), "screen_drop_by_span": {str(k): sum(1 for (i, j) in screen_drop if j - i == k) for k in (1, 2, 4, 8, 16, 32)},
           "zero_weight_edges": len(zero_w), "screen_drop_list": sorted([[int(i), int(j)] for (i, j) in screen_drop])}
    print(f"\n== {name}: {len(secs)} sections, {len(edges)} edges ({n_lr} long-range); triangle screening would drop "
          f"{len(screen_drop)} edges {res['screen_drop_by_span']}; zero-weight edges {len(zero_w)}", flush=True)
    sols = {}
    for tag, pre in (("rot_noscreen", False), ("rot_screen", True)):
        t0 = time.time()
        P, _, _ = PG.solve_poses(secs, dict(edges), ref, huber=10.0, method="rot", prescreen=pre)
        sols[tag] = P
        res[tag] = {"connected": len(P), "dropped": int(PG.LAST_SCREEN["dropped"]), "rescued": [[int(a), int(b)] for a, b in PG.LAST_SCREEN["rescued"]],
                    "seconds": round(time.time() - t0, 1)}
        print(f"  {tag}: connected {len(P)}/{len(secs)}, dropped {PG.LAST_SCREEN['dropped']}, rescued {len(PG.LAST_SCREEN['rescued'])}, {time.time() - t0:.1f}s", flush=True)
    sols["chain"] = PG.chain_affine(ref, secs, pairs)
    f = d / "pairs_g_lr" / "poses.npz"
    if f.exists():
        z = np.load(f)
        prod = {int(s): p for s, p in zip(z["secs"], z["P"])}
        res["max_dP_vs_production"] = max_dp(sols["rot_noscreen"], prod)
        print(f"  rot_noscreen vs stored poses.npz: max|dP| = {res['max_dP_vs_production']}", flush=True)
    res["max_dP_screen_vs_noscreen"] = max_dp(sols["rot_screen"], sols["rot_noscreen"])
    print(f"  screen vs noscreen: max|dP| = {res['max_dP_screen_vs_noscreen']}", flush=True)
    res["heldout"] = {}
    for tag, P in sols.items():
        rows = heldout(P, val, min_ncc)
        res["heldout"][tag] = {"summary": summarize(rows), "edges": rows}
        s = res["heldout"][tag]["summary"]
        print(f"  held-out {tag:13s}: all med/p90 {s['all']['med']:.1f}/{s['all']['p90']:.1f} px  "
              + "  ".join(f"k{k[1:]} {v['med']:.1f}/{v['p90']:.1f}" for k, v in s.items() if k != "all"), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/export/home/kongyan/vesselreg")
    ap.add_argument("--out", default="/export/home/kongyan/vesselreg/paper_ablation/screen_check.json")
    ap.add_argument("--stacks", default=",".join(s[0] for s in STACKS))
    a = ap.parse_args()
    out = {}
    for name, rel, start in STACKS:
        if name not in a.stacks.split(","):
            continue
        out[name] = run(name, Path(a.root).expanduser() / rel, start)
    o = Path(a.out).expanduser()
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text(json.dumps(out, indent=1))
    print("\nwrote", o, flush=True)


if __name__ == "__main__":
    main()
