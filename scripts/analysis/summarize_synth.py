# -*- coding: utf-8 -*-
"""已知真值实验的误差汇总 (本地): 读 analysis/assets/synth_eval/<ds>_<method>.jsonl 里每片的配准矩阵 Q_i
(理想输出坐标 → 该方法输出坐标; 理想输出 = 合成输入按已知位姿精确还原, 见 scripts/analysis/synth_eval.py),
估计该方法的全局画布偏移 F, 再算每片的位姿误差 E_i = Q_i · F^{-1}.

F 取参考片附近 (|i - ref| <= 10) 且配准可靠 (NCC >= 0.5) 的切片的 Q_i 逐元素中位数 (不能只用参考片:
它在弹性阶段可能被大幅非刚性形变, 自身的重配准不可靠). 统计只计配准可靠 (NCC >= 0.4) 的切片.

输出 analysis/assets/synth_eval_summary.json (供 Fig 13 / Table 7).
用法: python scripts/analysis/summarize_synth.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
DS = {"pancreas": 92, "brainA": 392, "brainB": 368}
METHODS = [("elastix_e2e", "itk-elastix (chain)"), ("valis", "VALIS"), ("dhr_e2e", "DeeperHistReg (chain)"), ("coda", "CODA (re-implemented, chain)"),
           ("ours", "Ours (full pipeline)"), ("coda_half", "CODA 0.5x scale (suppl.)")]
NCC_FRAME = 0.50
NCC_EVAL = 0.40
PX = 2048.0 / 1536.0
_c = 768.0
_th = np.linspace(0, 2 * np.pi, 6, endpoint=False)
_S = np.array([[_c, _c, 1.0]] + [[_c + r * np.cos(a), _c + r * np.sin(a), 1.0] for r in (350.0, 600.0) for a in _th])


def to3(M):
    return np.vstack([np.asarray(M, np.float64), [0.0, 0.0, 1.0]])


def main():
    summ = {}
    for ds, n in DS.items():
        ref = json.loads((HERE / "data" / "synth" / ds / "truth.json").read_text(encoding="utf-8"))["ref_idx"]
        for m, lab in METHODS:
            p = ASSETS / "synth_eval" / f"{ds}_{m}.jsonl"
            if not p.exists():
                continue
            rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            rows = [r for r in rows if "Q" in r]
            if len(rows) < 0.9 * n:
                print(f"[{ds}/{m}] only {len(rows)}/{n} sections evaluated, skip")
                continue
            rel = [r for r in rows if r["ncc"] >= NCC_FRAME]
            near = [r for r in rel if r["i"] != ref and abs(r["i"] - ref) <= 10]
            if len(near) < 3:
                near = sorted(rel, key=lambda r: abs(r["i"] - ref))[:8]
            F = np.median(np.stack([np.asarray(r["Q"], np.float64) for r in near]), axis=0)
            Finv = np.linalg.inv(to3(F))
            per = {}
            for r in rows:
                E = to3(np.asarray(r["Q"], np.float64)) @ Finv
                rot = float(np.degrees(np.arctan2(E[1, 0], E[0, 0])))
                ring = float(np.linalg.norm(_S @ E.T - _S, axis=1).mean()) * PX
                per[r["i"]] = [round(rot, 3), round(ring, 2), r["ncc"]]
            ok = [i for i, v in per.items() if v[2] >= NCC_EVAL]
            rot = np.array([abs(per[i][0]) for i in ok])
            ring = np.array([per[i][1] for i in ok])
            dist = np.array([abs(i - ref) for i in ok])
            far = dist >= max(10, 0.5 * max(abs(1 - ref), abs(n - ref)))

            def qq(v, p):
                return round(float(np.percentile(v, p)), 2) if len(v) else None

            summ.setdefault(ds, {})[m] = {
                "n": len(rows), "n_ok": len(ok), "ref": ref, "n_frame": len(near),
                "rot_med": qq(rot, 50), "rot_p90": qq(rot, 90), "rot_max": qq(rot, 100),
                "ring_med": round(float(np.median(ring)), 1) if len(ok) else None, "ring_p90": qq(ring, 90),
                "frac_rot_gt10": round(float((rot > 10).mean()), 3) if len(ok) else None,
                "far_rot_med": qq(rot[far], 50), "far_rot_p90": qq(rot[far], 90),
                "far_ring_med": round(float(np.median(ring[far])), 1) if far.any() else None,
                "far_ring_p90": qq(ring[far], 90),
                "ncc_med": round(float(np.median([r["ncc"] for r in rows])), 3),
                "per_sec": {str(i): v for i, v in per.items()},
            }
    (ASSETS / "synth_eval_summary.json").write_text(json.dumps(summ, indent=1))
    for ds, mm in summ.items():
        print(f"=== synth {ds}: pose error vs known pose (reliable sections NCC>={NCC_EVAL}; median / p90 / max) ===")
        for m, v in mm.items():
            print(f"  {m:12s} rot {v['rot_med']}/{v['rot_p90']}/{v['rot_max']}° ring {v['ring_med']}/{v['ring_p90']}px "
                  f">10°: {100 * v['frac_rot_gt10']:.0f}% | far half: rot {v['far_rot_med']}/{v['far_rot_p90']}° ring {v['far_ring_med']}/{v['far_ring_p90']}px "
                  f"| ncc {v['ncc_med']} (n_ok {v['n_ok']}/{v['n']}, frame from {v['n_frame']} sections)")


if __name__ == "__main__":
    main()
