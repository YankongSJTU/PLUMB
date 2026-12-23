# -*- coding: utf-8 -*-
"""汇总全局一致性审计 (analysis/assets/consistency/<ds>_<method>.jsonl → consistency_summary.json).

逐对查看后发现: 相隔 12 / 24 片的切片本身相似度有限, 对少数近对称的切片对, 360° 重配准会落到相差 ~180° 的错误解上
(旋转 ±165–180°, 环误差 ~870–890 px), 其 NCC 明显偏低 (多数 < 0.5). 因此只在该方法自身配准可靠 (NCC ≥ 0.50) 的切片对上
统计残差的中位数与 p90, 另外报告 "可靠且严重不一致" (|旋转| > 15° 或 位置 > 150 px) 的切片对比例.
不可靠对的数量本身也有信息: 输出若全局一致, 恒等解就能拿到高 NCC.
用法: python scripts/analysis/summarize_consistency.py
"""
import json
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
DS = ["pancreas", "brainA", "brainB"]
METHODS = ["raw", "elastix_e2e", "valis", "dhr_e2e", "pose", "stack_gw", "elastix_gw", "ants_gw", "dhr_gw", "stack_hr", "ours"]
NCC_REL = 0.50
GROSS_ROT, GROSS_RING = 15.0, 150.0


def q(v, p):
    return round(float(np.percentile(v, p)), 2) if len(v) else None


def main():
    summ = {}
    for ds in DS:
        for m in METHODS:
            p = ASSETS / "consistency" / f"{ds}_{m}.jsonl"
            if not p.exists():
                continue
            rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            rows = [r for r in rows if "error" not in r]
            for d in sorted({r["d"] for r in rows}):
                rr = [r for r in rows if r["d"] == d]
                rel = [r for r in rr if r["ncc"] >= NCC_REL]
                rot = np.array([abs(r["rot"]) for r in rel])
                ring = np.array([r["ring"] for r in rel])
                gross = sum(1 for r in rel if abs(r["rot"]) > GROSS_ROT or r["ring"] > GROSS_RING)
                summ.setdefault(ds, {})[m] = summ.setdefault(ds, {}).get(m, {})
                summ[ds][m][f"d{d}"] = {
                    "n": len(rr), "n_rel": len(rel),
                    "rot_med": q(rot, 50), "rot_p90": q(rot, 90),
                    "ring_med": q(ring, 50), "ring_p90": q(ring, 90),
                    "frac_gross": round(gross / max(1, len(rel)), 3),
                    "frac_unrel": round(1.0 - len(rel) / max(1, len(rr)), 3),
                    "ncc_med": round(float(np.median([r["ncc"] for r in rr])), 3),
                }
    (ASSETS / "consistency_summary.json").write_text(json.dumps(summ, indent=1))
    for ds, mm in summ.items():
        print(f"=== {ds}: residual pose between sections 12 / 24 apart in each method's output (reliable pairs: own NCC >= {NCC_REL}) ===")
        for m, v in mm.items():
            print(f"  {m:12s} " + " | ".join(
                f"d{d[1:]}: rot {v[d]['rot_med']}/{v[d]['rot_p90']}° pos {v[d]['ring_med']}/{v[d]['ring_p90']}px "
                f"gross {100 * v[d]['frac_gross']:.0f}% unrel {100 * v[d]['frac_unrel']:.0f}% (n={v[d]['n']})"
                for d in ("d12", "d24") if d in v))


if __name__ == "__main__":
    main()
