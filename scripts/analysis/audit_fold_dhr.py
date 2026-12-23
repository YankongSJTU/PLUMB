# -*- coding: utf-8 -*-
"""折叠审计 (DeeperHistReg Non-Rigid, 与 Table 1B 的 dhr_gw 完全相同的输入): 对每个数据集均匀抽样切片,
重跑 pass1 / pass2 两轮配准, 从 DHR 保存的位移场计算组织内 Jacobian 行列式:
  - 每轮增量场的折叠率与 jac_min
  - 两轮复合场 (u = u1 + u2(x+u1(x))) 的折叠率与 jac_min  (与我们方法的 "累计场" 口径一致)
输出 analysis/assets/fold_audit_dhr.json.  需要 GPU: sbatch --partition=gpu --gres=gpu:4 ...
用法: python -I scripts/analysis/audit_fold_dhr.py <dataset> <gpu_id>
"""
import sys
import json
import tempfile
import shutil
from pathlib import Path

import numpy as np
import cv2
import tifffile

ROOT = Path("/export/home/kongyan/vesselreg")
sys.path.insert(0, str(ROOT))
import run_sota_bench as SB            # noqa: E402
from vreg import qc as QC              # noqa: E402
from vreg.imio import imread, imwrite  # noqa: E402

BENCH = {"pancreas": "sota_bench/pancreas", "brainA": "sota_bench/brainA", "brainB": "sota_bench/brainB"}
STRIDE = {"pancreas": 2, "brainA": 4, "brainB": 4}   # 抽样间隔 → 约 46 / 98 / 92 片


def jac_in_tissue(u, m):
    jmin, jp1, jmed, fold = QC.jacobian_stats(u, m.astype(np.uint8))
    return float(jmin), float(jp1), float(jmed), float(fold)


def main():
    ds, gpu_id = sys.argv[1], sys.argv[2]
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    import torch
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    bench = ROOT / BENCH[ds]
    secs, ref = SB._read_bench_meta(bench)
    stride = STRIDE[ds]
    idxs = list(range(2, len(secs) - 2, stride))
    pose = np.stack([imread(bench / "pose_2048" / f"sec_{s:04d}.png", cv2.IMREAD_GRAYSCALE) for s in secs], axis=0)
    vmask = np.stack([imread(bench / "pose_2048_mask" / f"sec_{s:04d}.png", cv2.IMREAD_GRAYSCALE) for s in secs], axis=0)
    p1 = np.stack([imread(bench / "dhr_gw_2048" / "pass_1" / f"sec_{s:04d}.png", cv2.IMREAD_GRAYSCALE) for s in secs], axis=0)
    preset = "default_nonrigid_high_resolution"
    out = ROOT / "paper" / "assets" / f"fold_audit_dhr_{ds}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory(prefix=f"audit_{ds}_") as td:
        tdp = Path(td)
        for n, k in enumerate(idxs):
            s = secs[k]
            # pass 1: source = pose 图, target = pose 邻居模板;  pass 2: source = pass_1 输出, target = pass_1 邻居模板
            T1, _ = SB._build_template_2048(pose, vmask, k, neigh_r=2)
            T2, _ = SB._build_template_2048(p1, vmask, k, neigh_r=2)
            wsub = tdp / f"a_{s}_{n}"
            wsub.mkdir(parents=True, exist_ok=True)
            us = []
            fwh = None
            for pi, (src, tgt) in enumerate(((pose[k], T1), (p1[k], T2))):
                st, tt = wsub / f"src_{pi}.tif", wsub / f"tgt_{pi}.tif"
                tifffile.imwrite(str(st), np.stack([src] * 3, -1), photometric="rgb")
                tifffile.imwrite(str(tt), np.stack([tgt] * 3, -1), photometric="rgb")
                odir = wsub / f"o{pi}"
                odir.mkdir(exist_ok=True)
                g, _ = SB._dhr_run_pair(st, tt, odir, preset, dev, case_name=f"audit_{s}_{pi}")
                arr = None
                import SimpleITK as sitk
                for cand in (odir / "out" / "displacement_field.mha",):
                    if cand.exists():
                        arr = sitk.GetArrayFromImage(sitk.ReadImage(str(cand)))
                if arr is None or arr.ndim != 3 or arr.shape[0] != 2:
                    us.append(None)
                    continue
                # DHR 的位移场保存在预处理后的降采样网格上 (revert_*_postprocessing 从未被调用), 单位是该网格自身的像素:
                # tc_df_to_np_df 把归一化位移乘以 网格宽/2. 必须先缩放到源图分辨率再算 Jacobian, 否则梯度被低估
                # (2048/网格宽) 倍 —— 之前 run_sota_bench 日志里的 DHR fold 数值就是没缩放的, 偏低.
                u = np.transpose(arr, (1, 2, 0)).astype(np.float32)     # (Hf, Wf, 2), [...,0]=dx [...,1]=dy
                Hf, Wf = u.shape[:2]
                sx, sy = src.shape[1] / float(Wf), src.shape[0] / float(Hf)
                u = cv2.resize(u, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_LINEAR)
                u[..., 0] *= sx
                u[..., 1] *= sy
                fwh = [int(Wf), int(Hf)]
                us.append(u)
                shutil.rmtree(odir, ignore_errors=True)
            m_src = (pose[k] < 228) & (pose[k] > 10)
            row = {"sec": int(s), "field_wh": fwh}
            for pi, u in enumerate(us):
                if u is None:
                    row[f"pass{pi+1}"] = None
                    continue
                jm, jp1, jmed, fold = jac_in_tissue(u, m_src)
                row[f"pass{pi+1}"] = {"jac_min": round(jm, 5), "jac_p01": round(jp1, 5), "fold": round(fold, 6),
                                      "u_med": round(float(np.median(np.hypot(u[..., 0], u[..., 1])[m_src])), 2),
                                      "u_p99": round(float(np.percentile(np.hypot(u[..., 0], u[..., 1])[m_src], 99)), 2)}
            if us[0] is not None and us[1] is not None:
                u1, u2 = us
                H, W = u1.shape[:2]
                gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
                u2w = np.stack([cv2.remap(u2[..., c], gx + u1[..., 0], gy + u1[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                                for c in range(2)], axis=-1)
                uc = u1 + u2w
                jm, jp1, jmed, fold = jac_in_tissue(uc, m_src)
                row["cum"] = {"jac_min": round(jm, 5), "jac_p01": round(jp1, 5), "fold": round(fold, 6)}
            rows.append(row)
            # 每片落盘一次, 防止收尾统计出错时丢掉全部结果
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"summary": None, "rows": rows}, indent=1))
            if (n + 1) % 10 == 0 or n == len(idxs) - 1:
                print(f"  [{ds}] {n+1}/{len(idxs)} sec={s} pass1={row.get('pass1')} pass2={row.get('pass2')} cum={row.get('cum')}", flush=True)
            shutil.rmtree(wsub, ignore_errors=True)

    summ = {"n": len(rows)}
    for key in ("pass1", "pass2", "cum"):
        rr = [r[key] for r in rows if r.get(key)]
        if not rr:
            summ[key] = None
            continue
        folds = [r["fold"] for r in rr]
        jmins = [r["jac_min"] for r in rr]
        summ[key] = {"n": len(rr), "n_folded": int(sum(1 for f in folds if f > 0)),
                     "fold_max": round(max(folds), 6), "fold_mean": round(float(np.mean(folds)), 6),
                     "jac_min_worst": round(min(jmins), 5), "jac_min_med": round(float(np.median(jmins)), 5),
                     "u_med": round(float(np.median([r["u_med"] for r in rr])), 2) if all("u_med" in r for r in rr) else None}
    out = ROOT / "paper" / "assets" / f"fold_audit_dhr_{ds}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))
    print(f"[{ds}] SUMMARY {json.dumps(summ)}", flush=True)


if __name__ == "__main__":
    main()
