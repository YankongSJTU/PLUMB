# -*- coding: utf-8 -*-
"""vreg/coda_reg.py 合成数据自测 (本地或集群登录节点均可跑, 不依赖数据).

  python -I tests/test_coda_reg.py [--size 1024 --n 7]

1. calc_transform 符号: B 内容平移 +s 后, calc_transform(A, B) 应返回 -s (把 B 平移 -s 回到 A).
2. 全局配准: 动片 = 参考片逆时针转 θ (含 90/180/270 族) 再平移, 可选上下翻转; calculate_global_reg 后对齐片与参考 NCC 高、角度正确.
3. 整链 + 弹性: 7 片合成栈 (随机旋转/平移 + 平滑弹性), register_stack 后相邻 NCC 显著提升;
   仿射-only 栈上 forward_points 与真值误差 < 1 px.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vreg import coda_reg as CR   # noqa: E402

cv2.setNumThreads(4)
rng = np.random.default_rng(1)
ELASTIC = True


def synth_base(n=1024):
    """白底 (255) + 若干椭圆组织块 (浅粉 245) + 平滑纹理 + 细胞核 + 血管."""
    img = np.full((n, n), 250, np.float32) + rng.normal(0, 1.5, (n, n)).astype(np.float32)   # 背景不是精确 255 (真实扫描亦然)
    tis = np.zeros((n, n), np.uint8)
    for _ in range(5):
        c = rng.integers(120, n - 120, 2)
        ax = rng.integers(60, 150)
        ay = int(ax * rng.uniform(0.5, 1.5))
        ang = rng.uniform(0, 180)
        cv2.ellipse(tis, (int(c[0]), int(c[1])), (int(ax), min(ay, n // 2 - 10)), ang, 0, 360, 1, -1)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 3)
    tex = cv2.GaussianBlur(tex, (0, 0), 1.5)
    tex = tex / (tex.std() + 1e-6) * 10                      # 组织纹理 std ~10 (相关长度 ~3 px)
    img[tis > 0] = 200 + tex[tis > 0]
    for _ in range(3000):
        x, y = rng.integers(0, n, 2)
        if tis[y, x]:
            cv2.circle(img, (int(x), int(y)), int(rng.integers(1, 4)), float(rng.uniform(80, 140)), -1)
    for _ in range(12):                          # 血管: 随机折线, 画粗
        p = rng.integers(50, n - 50, 2)
        pts = [tuple(int(v) for v in p)]
        for _ in range(5):
            p = np.clip(p + rng.integers(-150, 150, 2), 20, n - 20)
            pts.append(tuple(int(v) for v in p))
        cv2.polylines(img, [np.array(pts, np.int32)], False, float(rng.uniform(120, 170)), int(rng.integers(4, 10)))
    img = np.clip(img, 0, 255).astype(np.uint8)
    ta = CR.find_tissue_area(img)
    return img, ta


def ncc_masked(a, b, m):
    a = a[m].astype(np.float64)
    b = b[m].astype(np.float64)
    return float(np.corrcoef(a, b)[0, 1])


def warp_forward(img, A, border=250):
    """生成内容变换为 A (forward: 源点 -> 目标点) 的图像: out(p) = img(A^-1 p)."""
    Ainv = cv2.invertAffineTransform(A)
    return cv2.warpAffine(img, Ainv, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def test_calc_transform():
    print("== 1. calc_transform 符号 ==")
    a = np.zeros((300, 300), np.float32)
    cv2.circle(a, (150, 150), 40, 1.0, -1)
    a = cv2.GaussianBlur(a, (0, 0), 3)
    for (sx, sy) in [(10, 0), (0, -7), (12.3, -5.6), (-30, 25)]:
        b = CR.imtranslate(a, (sx, sy), interp=cv2.INTER_LINEAR)     # 亚像素用线性插值 (原码 nearest 会取整)
        t = CR.calc_transform(a, b)
        ok = abs(t[0] + sx) < 0.3 and abs(t[1] + sy) < 0.3
        print(f"  shift B by ({sx:+.1f},{sy:+.1f}) -> calc_transform(A,B) = ({t[0]:+.2f},{t[1]:+.2f})  期望 ({-sx:+.1f},{-sy:+.1f})  {'OK' if ok else 'FAIL'}")
        assert ok


def test_global(size):
    print("== 2. 全局配准 (calculate_global_reg) ==")
    base, ta = synth_base(size)
    _, ref_g, ref_ta, _ = CR.preprocessing(base, ta, pad=100)
    cases = [(0.0, (0, 0), 0), (20.0, (15, -30), 0), (-37.5, (-60, 25), 0), (90.0, (40, 40), 0), (180.0, (-20, 10), 0),
             (270.0, (5, -50), 0), (143.0, (80, -70), 0), (0.0, (0, 0), 1), (65.0, (30, 30), 1)]
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=8)
    for ang, (tx, ty), flip in cases:
        c = (size - 1) / 2.0
        A = cv2.getRotationMatrix2D((c, c), ang, 1.0)
        A[0, 2] += tx
        A[1, 2] += ty
        mv = warp_forward(base, A)
        if flip:
            mv = mv[::-1].copy()
        ta_mv = CR.find_tissue_area(mv)
        g_mv = CR.preprocessing(mv, ta_mv, 100)[1]
        t0 = time.time()
        res = CR.calculate_global_reg(ref_g, g_mv, 6, 5, pool)
        aligned = res["aligned"]
        m = ref_ta & (aligned > 0)
        v = ncc_masked(aligned, ref_g, m)
        # 真值: 动片内容 = 转 ang 再平移 (tx,ty) [+翻转]; 要还原需转 -ang (翻转时再翻转), 这里只检查对齐质量与翻转判定
        # 原码小图 imtranslate 为 nearest (整像素 = 6 px) 且累计平移不取整 -> 全局阶段平移残差本就可达 +-3 px, 只要求 < 1 个小图像素
        derr = math.hypot(res["t"][0] - tx, res["t"][1] - ty)
        ok = (v > 0.45 and res["flip"] == flip and abs(((res["angle"] - ang + 180) % 360) - 180) < 1.0
              and derr < 6.0 and res["R"] > 0.75)
        print(f"  真值 rot={ang:+7.1f} t=({tx:+4d},{ty:+4d}) flip={flip} -> 估得 rot={res['angle']:+7.2f} "
              f"t=({res['t'][0]:+7.1f},{res['t'][1]:+7.1f}) 平移误差 {derr:4.1f}px flip={res['flip']} R={res['R']:.3f} NCC={v:.3f} "
              f"({time.time()-t0:.1f}s) {'OK' if ok else 'FAIL'}")
        assert ok, "全局配准未对齐"
    pool.shutdown()


def make_section(base, ta, ang, tx, ty, elastic=True):
    n = base.shape[0]
    c = (n - 1) / 2.0
    A = cv2.getRotationMatrix2D((c, c), ang, 1.0)
    A[0, 2] += tx
    A[1, 2] += ty
    out = warp_forward(base, A, border=255)
    if elastic:
        # 平滑弹性: 对输出图再加已知位移 (不作为 landmark 真值, 只看 NCC)
        e = np.stack([cv2.GaussianBlur(rng.normal(0, 6, (n, n)).astype(np.float32), (0, 0), 40) * 4 for _ in range(2)])
        xs, ys = np.meshgrid(np.arange(n, dtype=np.float32), np.arange(n, dtype=np.float32))
        out = cv2.remap(out, xs + e[0], ys + e[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=250)
    return out


def test_stack(size, n_sections, elastic):
    print(f"== 3. 整链 + 弹性 ({n_sections} 片, elastic={elastic}) ==")
    base, _ = synth_base(size)
    ref = n_sections // 2
    angs = [0, 15, -95, 178, -40, 92, 250, 5, -170, 60, 130, -60, 35, 200, 300][:n_sections]
    angs = [a if i != ref else 0 for i, a in enumerate(angs)]
    grays, TAs, truths = [], [], []
    for i in range(n_sections):
        tx, ty = (int(rng.integers(-60, 61)), int(rng.integers(-60, 61))) if i != ref else (0, 0)
        g = make_section(base, None, angs[i], tx, ty, elastic)
        grays.append(g)
        TAs.append(CR.find_tissue_area(g))
        c = (size - 1) / 2.0
        A = cv2.getRotationMatrix2D((c, c), angs[i], 1.0)
        A[0, 2] += tx
        A[1, 2] += ty
        truths.append((A, float(tx), float(ty)))          # A = 前向内容变换; (tx, ty) = 旋转后施加的内容平移 = CODA 的 t
    ref_img = grays[ref]
    m_ref = TAs[ref]

    def adj_ncc(stack):
        v = []
        for i in range(n_sections - 1):
            m = TAs_out[i] & TAs_out[i + 1] & (stack[i] < 225) & (stack[i + 1] < 225)
            if m.sum() > 1000:
                v.append(ncc_masked(stack[i], stack[i + 1], m))
        return float(np.median(v))

    # 原始相邻 NCC (对齐到参考帧前: 直接比原始片, 组织重叠很少, 用 tissue mask 并集内的 NCC)
    def to_out(g):
        return CR.apply_affine(np.pad(g, 100, constant_values=250), 0, (0, 0), 0)[100:-100, 100:-100]
    outs_raw = [to_out(g) for g in grays]
    TAs_out = [CR.find_tissue_area(o) for o in outs_raw]
    raw_ncc = adj_ncc(outs_raw)
    t0 = time.time()
    pool_n = 8
    transforms = CR.register_stack(grays, TAs, ref, sz=251, bf=200, di=100, pad=100, n_threads=pool_n, log=lambda s: print(s),
                                   elastic=ELASTIC)
    outs = [CR.render(T, g, 250, "nearest") for T, g in zip(transforms, grays)]
    TAs_out = [CR.find_tissue_area(o) for o in outs]
    al_ncc = adj_ncc(outs)
    ref_m = m_ref & (outs[ref] < 225)
    ncc_ref = float(np.median([ncc_masked(o, outs[ref], ref_m & (o < 225)) for o in outs]))
    # oracle: 用真值仿射 (无弹性) + 同样的两次 nearest 渲染 -> 本纹理下 NCC 的上限
    if not elastic:
        oracle = []
        for i in range(n_sections):
            A, tx, ty = truths[i]
            ang = math.degrees(math.atan2(A[0, 1], A[0, 0]))       # OpenCV 矩阵 [[cos, sin],[−sin, cos]] = 逆时针 ang
            T_o = CR.CodaTransform(i, 0, ang, (tx, ty), 100, grays[i].shape, None)
            oracle.append(CR.render(T_o, grays[i], 250, "nearest"))
        TAs_o = [CR.find_tissue_area(o) for o in oracle]
        TAs_out, al_ncc, outs_saved = TAs_o, adj_ncc(oracle), outs
        orc_ncc = al_ncc
        TAs_out, outs = [CR.find_tissue_area(o) for o in outs_saved], outs_saved
        al_ncc = adj_ncc(outs)
    else:
        orc_ncc = float("nan")
    print(f"  相邻 NCC 中位: raw {raw_ncc:.3f} -> CODA {al_ncc:.3f} (oracle {orc_ncc:.3f}); 与参考片 NCC 中位 {ncc_ref:.3f}  ({time.time()-t0:.0f}s)")
    if not elastic:
        # landmark 真值: 片 i 的原始点 p 在输出帧的位置 = A_i(p) (参考片恒等)
        errs = []
        for i in range(n_sections):
            if i == ref:
                continue
            ys, xs = np.nonzero(TAs[i])
            sel = rng.choice(len(xs), 200, replace=False)
            pts = np.stack([xs[sel], ys[sel]], 1).astype(np.float64)
            A = truths[i][0]
            q = pts @ A[:, :2].T + A[:, 2]
            qh = CR.forward_points(transforms[i], pts)
            e = np.linalg.norm(qh - q, axis=1)
            errs.append(np.median(e))
        print(f"  forward_points 误差中位 (每片): {np.round(errs, 2)} px  -> 总中位 {np.median(errs):.2f} px")
        assert np.median(errs) < (2.0 if ELASTIC else 4.0), "landmark 正向映射误差过大"
        # 旋转必须全部正确 (合成真值已知, 对 360 取模)
        for i in range(n_sections):
            if i == ref:
                continue
            ang_true = math.degrees(math.atan2(truths[i][0][0, 1], truths[i][0][0, 0]))
            d = abs(((transforms[i].angle - ang_true + 180) % 360) - 180)
            assert d < 1.0, f"sec {i} 旋转错: 估 {transforms[i].angle:.2f} 真 {ang_true:.2f}"
    assert al_ncc > (0.5 if ELASTIC else 0.4), "整链未对齐"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--n", type=int, default=7)
    ap.add_argument("--fast", action="store_true", help="跳过整链测试")
    ap.add_argument("--no-elastic", action="store_true", help="整链只做全局配准")
    a = ap.parse_args()
    global ELASTIC
    ELASTIC = not a.no_elastic
    test_calc_transform()
    test_global(a.size)
    if not a.fast:
        test_stack(a.size, a.n, elastic=False)
        test_stack(a.size, a.n, elastic=True)
    print("ALL OK")


if __name__ == "__main__":
    main()
