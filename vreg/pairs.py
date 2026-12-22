# -*- coding: utf-8 -*-
"""相邻片对配准: 粗仿射 + 血管 landmark BSpline + MI 精化. 每对存 npz."""
from pathlib import Path

import numpy as np
import cv2

from vreg.prep import load_section
from vreg.coarse import coarse_pair
from vreg import elastic as EL


def register_pair(secA, secB, mesh_lm=12, mesh_mi=10, iters=150):
    """secA/secB: prep.load_section 输出. 返回 dict(M, u, 统计).
    映射: aligned(x) = B(x + u(x)) (A 帧坐标)."""
    c = coarse_pair(secA, secB)
    h, w = secA["gray"].shape
    M = c["M"]
    B_w = cv2.warpAffine(secB["gray"], M, (w, h))
    mB_t = cv2.warpAffine((secB["tissue"] > 0).astype(np.uint8) * 255, M, (w, h))
    mB_h = cv2.warpAffine((secB["hole"] > 0).astype(np.uint8) * 255, M, (w, h))
    mB = ((mB_t > 0) & (mB_h == 0)).astype(np.uint8) * 255
    fA = ((secA["tissue"] > 0) & (secA["hole"] == 0)).astype(np.uint8) * 255
    # moving 血管点预变形到 A 帧
    if len(c["ptsB"]):
        ptsB_w = (M[:, :2] @ c["ptsB"].T + M[:, 2:3]).T
    else:
        ptsB_w = np.zeros((0, 2))

    u_lm = EL.landmark_bspline_u(c["ptsA"], ptsB_w, (h, w), mesh=mesh_lm)
    stages = ["affine"]
    if u_lm is not None:
        B_w1 = EL.warp_by_disp(B_w, u_lm)
        mB1 = EL.warp_by_disp(mB, u_lm, interp=cv2.INTER_NEAREST, border=0)
        stages.append("landmark")
    else:
        B_w1, mB1 = B_w, mB
    u_mi, stop = EL.mi_bspline_u(secA["gray"], B_w1, fA, mB1,
                                  mesh=mesh_mi, iters=iters)
    stages.append("mi")

    # u = u_M ∘ u_lm ∘ u_mi
    u = compose_chain([EL.affine_u(M, (h, w)), u_lm, u_mi])
    return {"M": M, "u": u, "coarse": c, "n_lm": int(len(c["ptsA"])),
            "stages": stages, "stop": stop}


def compose_chain(us):
    us = [u for u in us if u is not None]
    if not us:
        return None
    out = us[0]
    for u in us[1:]:
        out = EL.compose_u(out, u)
    return out.astype(np.float32)


def save_pair(out_dir, i, res):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    c = res["coarse"]
    np.savez_compressed(
        str(out_dir / f"pair_{i:04d}_{i+1:04d}.npz"),
        M=res["M"], u=res["u"],
        dice=c["dice"], n_match=c["n_match"], n_inlier=c["n_inlier"],
        n_lm=res["n_lm"])


def load_pair(out_dir, i):
    z = np.load(str(Path(out_dir) / f"pair_{i:04d}_{i+1:04d}.npz"))
    return {"M": z["M"], "u": z["u"], "dice": float(z["dice"]),
            "n_match": int(z["n_match"]), "n_inlier": int(z["n_inlier"]),
            "n_lm": int(z["n_lm"])}


def warp_B_to_A(secB_img, M, u):
    """把 B 图按 (M, u) 变到 A 帧."""
    h, w = u.shape[:2]
    Bw = cv2.warpAffine(secB_img, M, (w, h))
    return EL.warp_by_disp(Bw, u)
