# -*- coding: utf-8 -*-
"""镜像 (翻转) 假设检验: 同一玻片上的两个切面是各自摆放的, 有的被翻了个面 → 解剖左右反转, 任何旋转都对不上.

对片对 (A, B) 分别在 H0 (B 原样) / H1 (B 绕画布竖轴翻转) 下做粗对齐 (360° 旋转候选 + 局部精化),
比较组织内模糊灰度 NCC: 正确假设下相邻片的 NCC 明显更高. 翻转轴任取一个即可 (flip_x = rot180·flip_y).
约定与 run_pairs 一致: 返回的 M 把 B 帧 (原始, 未翻转) 坐标映到 A 帧; H1 的 M 已左乘翻转 F.
"""
import numpy as np
import cv2

from vreg import coarse as CO
from vreg import posegraph as PG


def flip_work(B):
    """工作图 (gray/tissue/hole) 绕画布竖轴翻转."""
    return {"gray": cv2.flip(B["gray"], 1), "tissue": cv2.flip(B["tissue"], 1), "hole": cv2.flip(B["hole"], 1)}


def flip_mat(w):
    """x → (w-1) - x 的 3x3 齐次矩阵."""
    return np.array([[-1.0, 0.0, w - 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def best_align(A, B, refine=True, dth_max=5.0):
    """全局粗对齐 (rotation_candidates) + 可选的局部精化 (±45° NCC 扫描 + MI similarity, 带验收).
    返回 dict(M, ncc, iou, rot, ncc_coarse)."""
    cands = CO.rotation_candidates(A["tissue"], B["tissue"], A["gray"], B["gray"])
    M, iou, ncc = cands[0]
    ncc_coarse = ncc
    mi_ok = 0
    if refine and iou >= 0.15:
        r = PG.refine_edge(A, B, M, kind="similarity")
        M, ncc, iou, mi_ok = r["M"], r["ncc"], CO._iou_of(A["tissue"], B["tissue"], r["M"]), r["mi_ok"]
    return {"M": np.asarray(M, np.float64), "ncc": float(ncc), "iou": float(iou),
            "rot": PG.rot(M), "ncc_coarse": float(ncc_coarse), "mi_ok": int(mi_ok)}


def flip_test(A, B, refine=True):
    """两个镜像假设下的最佳对齐. M1 已换算回 B 的原始帧 (含翻转)."""
    h, w = A["gray"].shape
    r0 = best_align(A, B, refine=refine)
    r1 = best_align(A, flip_work(B), refine=refine)
    M1 = r1["M"] @ flip_mat(w)                       # (2x3)@(3x3): B 原始帧 → 翻转后 → A 帧
    return {"ncc0": r0["ncc"], "rot0": r0["rot"], "iou0": r0["iou"], "M0": r0["M"], "mi0": r0["mi_ok"],
            "ncc1": r1["ncc"], "rot1": r1["rot"], "iou1": r1["iou"], "M1": M1, "mi1": r1["mi_ok"],
            "ncc0_coarse": r0["ncc_coarse"], "ncc1_coarse": r1["ncc_coarse"]}
