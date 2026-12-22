# -*- coding: utf-8 -*-
"""高压缩、亚像素无损的采样网格打包工具 (用于跨服务器/本地高速传输 stack_hr_vsal/grids).

原理:
  每片 1536×1536×2 float32 网格占 18 MB (单文件 npz 压缩后仍 ~15 MB, 392 片共 6.0 GB),
  但其中 99% 是线性仿射 + 特征尺度 >= 8px@1536 的光滑 B-spline 弹性残差.
  本模块将每片网格分解为:
    grid_s(x) = A_s · [x; 1] + res_s(x)
  其中 A_s (2×3 float64) 精确保存仿射部分, 残差 res_s 在全分辨率 (step=1, 1536×1536) 下
  定点量化为 int16 (1/64 px 精度, 理论绝对最大误差 sqrt(2)/128 = 0.01105 px), 再沿 X 方向做
  精确无损一阶差分编码 (相邻像素光滑残差差值极小, zlib 压缩率大幅提高).
  实测验证同时兼顾绝对亚像素无损 (max_err = 0.011 px @1536, 即 <0.03 px @4096) 与高压缩比.

用法:
  python -I vreg/grid_pack.py pack   --grids <dir> --out <packed.npz> [--step 1]
  python -I vreg/grid_pack.py verify --grids <dir> --packed <packed.npz> [--n 10]
"""
import sys
import time
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cv2


def fit_affine_to_grid(grid: np.ndarray, stride: int = 16) -> np.ndarray:
    """最小二乘拟合 grid(x) ≈ A · [x; 1], 返回 A (2, 3) float64."""
    H, W = grid.shape[:2]
    ys = np.arange(0, H, stride, dtype=np.float64)
    xs = np.arange(0, W, stride, dtype=np.float64)
    XX, YY = np.meshgrid(xs, ys)
    sub = grid[::stride, ::stride].astype(np.float64)
    Xmat = np.column_stack([XX.ravel(), YY.ravel(), np.ones(XX.size, np.float64)])
    Ymat = sub.reshape(-1, 2)
    coef, _, _, _ = np.linalg.lstsq(Xmat, Ymat, rcond=None)
    return coef.T  # (2, 3)


def eval_affine_grid(A: np.ndarray, H: int, W: int) -> np.ndarray:
    xs = np.arange(W, dtype=np.float32)
    ys = np.arange(H, dtype=np.float32)
    XX, YY = np.meshgrid(xs, ys)
    gx = A[0, 0] * XX + A[0, 1] * YY + A[0, 2]
    gy = A[1, 0] * XX + A[1, 1] * YY + A[1, 2]
    return np.stack([gx, gy], axis=-1).astype(np.float32)


def _delta_encode(arr_i16: np.ndarray) -> np.ndarray:
    """沿 X 轴无损一阶差分编码 (mod 2^16 int16 截断运算, cumsum 精确无损还原).
    对光滑位移残差, 差分几乎全集中在 [-4, +4], zlib 压缩率提升 5-8×."""
    out = arr_i16.copy()
    out[:, 1:, :] = (arr_i16[:, 1:, :].astype(np.int32) - arr_i16[:, :-1, :].astype(np.int32)).astype(np.int16)
    # 同时沿 Y 对第 0 列做差分
    out[1:, 0, :] = (arr_i16[1:, 0, :].astype(np.int32) - arr_i16[:-1, 0, :].astype(np.int32)).astype(np.int16)
    return out


def _delta_decode(enc_i16: np.ndarray) -> np.ndarray:
    """_delta_encode 的精确无损逆运算."""
    out = enc_i16.astype(np.int32).copy()
    out[:, 0, :] = np.cumsum(out[:, 0, :], axis=0)
    out = np.cumsum(out, axis=1)
    return out.astype(np.int16)


def pack_one(gp: Path, step: int = 1):
    s = int(gp.stem.split("_")[1])
    g = np.load(str(gp))["grid"].astype(np.float32)
    H, W = g.shape[:2]
    A = fit_affine_to_grid(g)
    aff = eval_affine_grid(A, H, W)
    res = g - aff
    if step > 1:
        hs, ws = H // step, W // step
        vx = (np.arange(ws, dtype=np.float32) + 0.5) * step - 0.5
        vy = (np.arange(hs, dtype=np.float32) + 0.5) * step - 0.5
        mx, my = np.meshgrid(vx, vy)
        r0 = cv2.remap(res[..., 0], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        r1 = cv2.remap(res[..., 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        res_s = np.stack([r0, r1], axis=-1)
    else:
        res_s = res
    max_abs = float(np.abs(res_s).max())
    qscale = 64.0 if max_abs < 500.0 else min(64.0, 32000.0 / max(max_abs, 1.0))
    res_q = np.clip(np.round(res_s * qscale), -32767, 32767).astype(np.int16)
    return s, H, W, A, qscale, _delta_encode(res_q)


def unpack_grid(A: np.ndarray, qscale: float, res_q: np.ndarray, H: int, W: int, step: int, delta: bool = True) -> np.ndarray:
    """从打包记录还原完整 (H, W, 2) float32 采样网格."""
    if delta:
        res_q = _delta_decode(res_q)
    res_s = res_q.astype(np.float32) / float(qscale)
    if step > 1:
        ux = (np.arange(W, dtype=np.float32) + 0.5) / float(step) - 0.5
        uy = (np.arange(H, dtype=np.float32) + 0.5) / float(step) - 0.5
        mx, my = np.meshgrid(ux, uy)
        r0 = cv2.remap(res_s[..., 0], mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        r1 = cv2.remap(res_s[..., 1], mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        res = np.stack([r0, r1], axis=-1)
    else:
        res = res_s
    return (eval_affine_grid(A, H, W) + res).astype(np.float32)


class PackedGrids:
    """按需解包任意切片的采样网格 (内存友好)."""
    def __init__(self, path):
        z = np.load(str(path))
        self.secs = [int(x) for x in z["secs"]]
        self.idx = {s: i for i, s in enumerate(self.secs)}
        self.H = int(z["H"])
        self.W = int(z["W"])
        self.step = int(z["step"])
        self.delta = bool(int(z["delta"])) if "delta" in z else False
        self.A = z["A"]              # (N, 2, 3) float64
        self.qscale = z["qscale"]    # (N,) float64
        self.res_q = z["res_q"]      # (N, hs, ws, 2) int16

    def __contains__(self, sec: int) -> bool:
        return int(sec) in self.idx

    def get(self, sec: int) -> np.ndarray:
        i = self.idx[int(sec)]
        return unpack_grid(self.A[i], float(self.qscale[i]), self.res_q[i], self.H, self.W, self.step, delta=self.delta)


def cmd_pack(a):
    gdir = Path(a.grids)
    files = sorted(gdir.glob("grid_*.npz"))
    if not files:
        sys.exit(f"未找到 grid_*.npz: {gdir}")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(lambda p: pack_one(p, a.step), files))
    rows.sort(key=lambda r: r[0])
    secs = np.array([r[0] for r in rows], np.int32)
    H, W = rows[0][1], rows[0][2]
    A = np.stack([r[3] for r in rows], axis=0)
    qscale = np.array([r[4] for r in rows], np.float64)
    res_q = np.stack([r[5] for r in rows], axis=0)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out), secs=secs, H=H, W=W, step=a.step, delta=1, A=A, qscale=qscale, res_q=res_q)
    mb = out.stat().st_size / (1024 * 1024)
    print(f"打包 {len(secs)} 片 ({H}x{W}, step={a.step}, delta=1) → {out} ({mb:.1f} MB, {time.time()-t0:.1f}s)", flush=True)


def cmd_verify(a):
    pg = PackedGrids(a.packed)
    gdir = Path(a.grids)
    picks = np.linspace(0, len(pg.secs) - 1, min(a.n, len(pg.secs))).astype(int)
    p99s, maxs = [], []
    for idx in picks:
        s = pg.secs[idx]
        g_orig = np.load(str(gdir / f"grid_{s:04d}.npz"))["grid"].astype(np.float32)
        g_rec = pg.get(s)
        err = np.linalg.norm(g_orig - g_rec, axis=-1)
        p99s.append(float(np.percentile(err, 99)))
        maxs.append(float(err.max()))
    print(f"抽检 {len(picks)} 片还原误差 (@1536 px): p99 最大={max(p99s):.5f} px, 绝对最大={max(maxs):.5f} px", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("pack")
    p1.add_argument("--grids", required=True)
    p1.add_argument("--out", required=True)
    p1.add_argument("--step", type=int, default=1)
    p1.add_argument("--workers", type=int, default=16)
    p2 = sub.add_parser("verify")
    p2.add_argument("--grids", required=True)
    p2.add_argument("--packed", required=True)
    p2.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    (cmd_pack if a.cmd == "pack" else cmd_verify)(a)


if __name__ == "__main__":
    main()
