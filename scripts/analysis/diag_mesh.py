"""MI BSpline 网格粗细 vs 单对增益 / 形变幅度 / 相邻对弹性场一致性."""
import sys
sys.path.insert(0, ".")
sys.path.insert(0, "diag")
import numpy as np, cv2
from run_pairs import load_work
from vreg.coarse import coarse_pair
from vreg import elastic as EL
from diag_lm_coherence import ncc_tissue

ds = sys.argv[1]
idx = [int(x) for x in sys.argv[2].split(",")]
meshes = [int(x) for x in sys.argv[3].split(",")]
print(f"=== {ds} ===")
fields = {m: [] for m in meshes}
for i in idx:
    A = load_work(ds, i); B = load_work(ds, i + 1)
    if A is None or B is None or A["tissue"].sum() == 0 or B["tissue"].sum() == 0:
        continue
    h, w = A["gray"].shape
    c = coarse_pair(A, B)
    M = c["M"]
    B_w = cv2.warpAffine(B["gray"], M, (w, h))
    mB = ((cv2.warpAffine((B["tissue"] > 0).astype(np.uint8) * 255, M, (w, h)) > 0) &
          (cv2.warpAffine((B["hole"] > 0).astype(np.uint8) * 255, M, (w, h)) == 0))
    fA = (A["tissue"] > 0) & (A["hole"] == 0)
    n0 = ncc_tissue(A["gray"], B_w, fA, mB)
    row = [f"{i:3d}: ncc0={n0:.3f}"]
    for mesh in meshes:
        u_mi, stop = EL.mi_bspline_u(A["gray"], B_w, fA.astype(np.uint8) * 255, mB.astype(np.uint8) * 255, mesh=mesh)
        if u_mi is None:
            row.append(f"m{mesh}: FAIL"); fields[mesh].append(None); continue
        B_w2 = EL.warp_by_disp(B_w, u_mi)
        mB2 = EL.warp_by_disp(mB.astype(np.uint8) * 255, u_mi, interp=cv2.INTER_NEAREST, border=0) > 0
        n2 = ncc_tissue(A["gray"], B_w2, fA, mB2)
        mag = float(np.percentile(np.linalg.norm(u_mi, axis=-1)[fA], 95))
        # 形变场的"粗糙度": 位移场的梯度能量 (真实大尺度形变应低)
        gy, gx = np.gradient(u_mi[..., 0]), np.gradient(u_mi[..., 1])
        gy2, gx2 = np.gradient(u_mi[..., 1]), np.gradient(u_mi[..., 0])
        rough = float(np.mean(np.sqrt(gx[0] ** 2 + gx[1] ** 2 + gy[0] ** 2 + gy[1] ** 2)[fA]))
        row.append(f"m{mesh}: Δncc={n2-n0:+.3f} |u|p95={mag:3.0f} rough={rough:.2f}")
        fields[mesh].append(u_mi)
    print("  " + " | ".join(row), flush=True)
# 相邻对弹性场相关
for mesh in meshes:
    fs = fields[mesh]
    cors = []
    for a, b in zip(fs[:-1], fs[1:]):
        if a is None or b is None:
            continue
        m = (np.linalg.norm(a, axis=-1) > 0) | (np.linalg.norm(b, axis=-1) > 0)
        num = (a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1])[m].sum()
        den = np.sqrt(((a ** 2).sum(-1)[m].sum()) * ((b ** 2).sum(-1)[m].sum()))
        cors.append(num / den)
    print(f"mesh {mesh}: 相邻对相关 {np.round(cors, 2)}")
