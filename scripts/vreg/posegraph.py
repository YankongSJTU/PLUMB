# -*- coding: utf-8 -*-
"""位姿图: 用多跨度的片对约束消除顺序复合的仿射漂移.

顺序复合 (ref→…→s) 的逐对仿射误差相互独立, 累积成随机游走 (旋转 ~1.8°·√N, 平移同理):
392 片的 brainA 从中间参考片走到端点会漂几十度, 单对精度再高也只是减小步长.
把每个切面的绝对仿射 P_s (ref 帧 → 片 s 帧, 2x3) 作为未知量, 每个已配准片对 (i, j) 给出
线性约束 P_i·r ≈ M_ij·P_j·r (M_ij: 片 j 帧 → 片 i 帧), 对若干采样点 r 取鲁棒 (IRLS/Huber)
最小二乘一次解出. 相邻对保证局部精度, 跨 k 片的长程边把漂移 "闭合" 掉.

长程边 (i, i+k) 的初值取链乘积 (已漂移 k 步, 几度以内), 只需在初值附近做局部旋转/尺度扫描
(组织内模糊灰度 NCC) 再 MI 精化 —— 不做全局 360° 搜索 (k>1 的片解剖差异大, IoU 旋转扫描会锁错).
约定与 run_pairs/stackwise 一致: M (2x3) 把后一片 (B) 帧坐标映到前一片 (A) 帧: x_A = M·x_B."""
from pathlib import Path

import numpy as np
import cv2

from vreg import stackwise as SW
from vreg import elastic as EL
from vreg.coarse import ncc_warped, _iou_of


def to3(M):
    return np.vstack([M, [0, 0, 1]])


def load_pair_affine(pairs_dir):
    """只读相邻对的仿射与小字段 (不解压 u 位移场: SW.load_pairs 每对要读 ~18MB, 16 个子进程并发时内存吃不消).
    返回 {(i,j): dict(M, span, lowconf, fallback, ncc, dice)}; 超时兜底的 npz 没有 ncc 字段, 标 fallback=-1."""
    out = {}
    for f in Path(pairs_dir).glob("pair_*.npz"):
        try:
            i, j = [int(x) for x in f.stem.split("_")[1:3]]
        except Exception:
            continue
        z = np.load(str(f))
        out[(i, j)] = {"M": z["M"].astype(np.float64), "span": int(z["span"]),
                       "lowconf": int(z["lowconf"]),
                       "fallback": int(z["fallback"]) if "fallback" in z else -1,
                       "ncc": float(z["ncc"]) if "ncc" in z else 0.0,
                       "dice": float(z["dice"])}
    return out


def chain_M(pairs, s, k):
    """链乘积 M_{s,s+k} (片 s+k 帧 → 片 s 帧), 沿相邻对 (含跨接) 走 k 片. 断链返回 (None, None)."""
    M = np.eye(3)
    pos = s
    for _ in range(k):
        nxt = SW._next_key(pairs, pos, +1)
        if nxt is None:
            return None, None
        j, p = nxt
        M = to3(p["M"]) @ M
        pos = j
    return M[:2], pos


def about(M, c, s=1.0, th=0.0):
    """在 A 帧里绕点 c 做 (绕质心) 缩放 s + 旋转 th: x → c + s·R(th)(Mx − c)."""
    R = s * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    A = R @ M[:, :2]
    t = c + R @ (M[:, 2] - c)
    return np.hstack([A, t[:, None]])


def rot(M):
    return float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))


def rot_polar(M):
    """仿射线性部分的旋转角 (极分解, 最接近的正交阵). 对各向异性/带剪切的 M, 首列方向 rot(M) 有偏:
    diag(1.1, 0.9) 转 45° 的首列方向是 39.3°. 角度位姿图必须用它 (RANSAC 仿射相邻边不是相似变换,
    brainA 上两种取法让每片绝对旋转差出 ~1°)."""
    U_, _, Vt = np.linalg.svd(np.asarray(M, np.float64)[:, :2])
    R = U_ @ Vt
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


def valid_masks(A, B):
    return (A["tissue"] > 0) & (A["hole"] == 0), (B["tissue"] > 0) & (B["hole"] == 0)


def local_scan(A, B, M0, dth=45.0, step=2.5, scales=(1.0,), blur=8.0):
    """在链初值 M0 附近扫描旋转 (±dth) 和尺度, 目标 = 组织内模糊灰度 NCC.
    窗口取 ±45°: 链上有坏对 (LOWCONF/碎片, 或粗对齐旋转本身错了 20°) 时跨过去的链初值能偏几十度,
    ±12°/±30° 实测都会触边. 粗扫 (step) 取最大后在其 ±step 内按 0.5° 细扫.
    返回 (M_best, ncc_init, ncc_best, dth_best)."""
    tA, tB = A["tissue"], B["tissue"]
    n0 = ncc_warped(A["gray"], B["gray"], tA, tB, M0, blur=blur)
    ys, xs = np.nonzero(tB)
    c = (M0[:, :2] @ np.array([xs.mean(), ys.mean()]) + M0[:, 2])    # B 组织质心在 A 帧的位置
    best = (n0, M0, 0.0, 1.0)
    for s in scales:
        for d in np.arange(-dth, dth + 1e-6, step):
            M = about(M0, c, s, np.deg2rad(d))
            v = ncc_warped(A["gray"], B["gray"], tA, tB, M, blur=blur)
            if v > best[0]:
                best = (v, M, d, s)
    for d in np.arange(best[2] - step, best[2] + step + 1e-6, 0.5):
        M = about(M0, c, best[3], np.deg2rad(d))
        v = ncc_warped(A["gray"], B["gray"], tA, tB, M, blur=blur)
        if v > best[0]:
            best = (v, M, d, best[3])
    return best[1], n0, best[0], best[2]


def overlap_frac(A, B, M):
    """对齐后 B 组织落在 A 组织内的比例."""
    h, w = A["tissue"].shape
    wb = cv2.warpAffine((B["tissue"] > 0).astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST) > 0
    n = wb.sum()
    return float((wb & (A["tissue"] > 0)).sum() / n) if n else 0.0


def refine_edge(A, B, M0, kind="similarity", scan=True, drot_max=5.0, scale_range=(0.9, 1.1)):
    """一条长程边: 局部扫描 (NCC, 可靠) → MI 精化 (亚像素/亚角度, 但会跑飞, 带验收).
    MI 结果只有同时满足 NCC 不降 (>扫描结果 −0.01)、旋转变化 ≤drot_max、尺度在范围内才接受,
    否则保留扫描结果 (mi_ok=0). 返回 dict(M, ncc_init, ncc_scan, ncc, overlap, stop, dth, mi_ok)."""
    fA, mB = valid_masks(A, B)
    dth = 0.0
    if scan:
        M0, n_init, n_scan, dth = local_scan(A, B, M0)
    else:
        n_init = n_scan = ncc_warped(A["gray"], B["gray"], A["tissue"], B["tissue"], M0)
    M1, stop = EL.affine_mi_refine(M0, A["gray"], B["gray"], fA, mB, kind=kind)
    n1 = ncc_warped(A["gray"], B["gray"], A["tissue"], B["tissue"], M1)
    s1 = float(np.sqrt(abs(np.linalg.det(M1[:, :2]))))
    ok = (n1 >= n_scan - 0.01) and abs(rot(M1) - rot(M0)) <= drot_max \
        and scale_range[0] <= s1 <= scale_range[1]
    if not ok:
        M1, n1 = M0, n_scan
    return {"M": M1, "ncc_init": n_init, "ncc_scan": n_scan, "ncc": n1,
            "overlap": overlap_frac(A, B, M1), "stop": str(stop), "dth": dth,
            "kind": kind, "mi_ok": int(ok)}


def global_edge(A, B, n_cand=3, dth=12.0, min_iou=0.15):
    """360° 全局搜索的片对对齐 (不依赖链/位姿初值): rotation_candidates (IoU 峰 ∪ NCC 峰, 与相邻对的粗对齐
    同一套) → 前 n_cand 个候选各自局部扫描 (±dth) + MI 精化 (带验收) → 取 NCC 最高的.
    brainB 实测: 切片逐片随机摆放, 1/4 的相邻对不可靠, 断点两侧整块差几十到一百多度 —— 长程边只在
    链/位姿初值附近 ±45° 扫描时窗口里根本没有真解 (dth 触边, NCC 0.1-0.4), 全局搜索同一批边 NCC 0.45-0.72."""
    from vreg.coarse import rotation_candidates
    cands = rotation_candidates(A["tissue"], B["tissue"], A["gray"], B["gray"])
    best = None
    n_cc = ncc_warped(A["gray"], B["gray"], A["tissue"], B["tissue"], cands[0][0])
    for rank, (M, iou, ncc) in enumerate(cands[:n_cand]):
        if iou < min_iou:
            continue
        M1, n_init, n_scan, d = local_scan(A, B, M, dth=dth, step=2.0)
        r = refine_edge(A, B, M1, kind="similarity", scan=False)
        r["rot_coarse"] = rot(M)
        r["rank"] = rank
        if best is None or r["ncc"] > best["ncc"]:
            best = r
    if best is None:
        best = refine_edge(A, B, cands[0][0], kind="similarity", scan=False)
        best["rot_coarse"], best["rank"] = rot(cands[0][0]), 0
    best["ncc_top1"] = n_cc
    return best


def load_edges(pairs_dir):
    """读取 edge_*.npz → {(i,j): dict}. 也可以把 pairs 目录里的 pair_*.npz 当相邻边读 (字段不同)."""
    out = {}
    for f in Path(pairs_dir).glob("*.npz"):
        try:
            i, j = [int(x) for x in f.stem.split("_")[1:3]]
        except Exception:
            continue
        z = np.load(str(f))
        if "ncc" not in z or "kind" not in z:
            continue
        out[(i, j)] = {"M": z["M"], "ncc": float(z["ncc"]), "ncc_init": float(z["ncc_init"]),
                       "ncc_scan": float(z["ncc_scan"]), "overlap": float(z["overlap"]),
                       "dth": float(z["dth"]), "kind": str(z["kind"]), "mi_ok": int(z["mi_ok"])}
    return out


LAST_SCREEN = {}   # solve_poses 最近一次预筛的统计 (dropped/rescued/n_edges)
_DBG = {}      # 调试钩子: 非空 dict 时 solve_poses 存入线性系统 (diag 用)


def _samples(rings=((350.0, 6), (600.0, 6)), c=(768.0, 768.0)):
    pts = [[c[0], c[1], 1.0]]
    for r, n in rings:
        for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
            pts.append([c[0] + r * np.cos(a), c[1] + r * np.sin(a), 1.0])
    return np.array(pts)


def _ring_cost(Ma, Mb, S):
    """两个 "后片→前片" 变换在采样环上的平均位置差 (px)."""
    return float(np.linalg.norm(S @ to3(Ma).T - S @ to3(Mb).T, axis=1).mean())


def screen_edges(edges, thr0=20.0, thr_k=3.0, spans=(1, 2, 4, 8, 16)):
    """三角形一致性预筛 (解之前的粗大错误边剔除): 对 a ∈ spans 的每个三角形
    [(s,s+a), (s+a,s+2a), (s,s+2a)], 比较 M1·M2 与 M3 的环上位置差, 超过 thr0 + thr_k·a 记为不一致.
    一条边所参与的三角形 **全部** 不一致才剔除 (坏边让它两侧的三角形都坏; 好边只有与坏边共有的那个坏).
    返回 (剔除的边集合, {边: (不一致三角形数, 三角形总数)})."""
    S = _samples()
    tot, bad = {}, {}
    for a in spans:
        for (i, j) in edges:
            k1, k2, k3 = (i, i + a), (i + a, i + 2 * a), (i, i + 2 * a)
            if k1 in edges and k2 in edges and k3 in edges:
                r = _ring_cost((to3(edges[k1][0]) @ to3(edges[k2][0]))[:2], edges[k3][0], S)
                for k in (k1, k2, k3):
                    tot[k] = tot.get(k, 0) + 1
                    bad[k] = bad.get(k, 0) + int(r > thr0 + thr_k * a)
    drop = {k for k in tot if k in bad and bad[k] == tot[k]}
    return drop, {k: (bad.get(k, 0), tot[k]) for k in tot}


def solve_logscale(secs, edges, ref, iters=15, huber=0.05):
    """各片尺度的标量鲁棒 LS: log s_i − log s_j = log scale(M_ij), s_ref = 1. (Huber IRLS, 稠密小系统)
    尺度单独定好再固定, 是为了去掉位姿图的退化模: 位姿带尺度自由度时, 把所有片整体缩到 0 可以让
    旋转离群边的残差 (正比于 尺度×半径) 消失, 鲁棒损失反而偏爱这个解 (实测位姿 scale 全变 0.03)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    comp, stack = {ref}, [ref]
    adj = {}
    for (i, j) in edges:
        if i in secs and j in secs:
            adj.setdefault(i, []).append(j)
            adj.setdefault(j, []).append(i)
    while stack:
        s = stack.pop()
        for t in adj.get(s, []):
            if t not in comp:
                comp.add(t)
                stack.append(t)
    idx = {s: n for n, s in enumerate(sorted(comp - {ref}))}
    keys = [k for k in edges if k[0] in comp and k[1] in comp and k[0] != k[1]]
    if not keys:
        return {}
    rows, cols, vals, lin, y = [], [], [], [], []
    r = 0
    for k in keys:
        i, j = k
        Me = edges[k][0]
        d = 0.5 * np.log(max(abs(np.linalg.det(Me[:, :2])), 1e-12))
        rws = []
        if i != ref:
            rows.append(r); cols.append(idx[i]); vals.append(1.0)
        if j != ref:
            rows.append(r); cols.append(idx[j]); vals.append(-1.0)
        y.append(d)
        rws.append(r)
        r += 1
        lin.append(rws)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, len(idx)))
    yv = np.array(y)
    w = {k: 1.0 for k in keys}
    x = np.zeros(len(idx))
    row_w = np.ones(r)
    for k, rws in zip(keys, lin):
        row_w[rws] = edges[k][1]
    for _ in range(iters):
        sw = np.sqrt(row_w)
        for k, rws in zip(keys, lin):
            sw[rws] = np.sqrt(row_w[rws] * w[k])
        Aw = A.multiply(sw[:, None])
        x = spla.spsolve((Aw.T @ Aw).tocsc() + 1e-9 * sp.eye(len(idx), format="csc"), Aw.T @ (yv * sw))
        pos = {ref: 0.0}
        for s, q in idx.items():
            pos[s] = x[q]
        for k in keys:
            i, j = k
            rr = abs(pos[i] - pos[j] - 0.5 * np.log(max(abs(np.linalg.det(edges[k][0][:, :2])), 1e-12)))
            w[k] = min(1.0, huber / max(rr, 1e-9))
    return {s: float(np.exp(v)) for s, v in pos.items()}


def _prep_edges(secs, edges, ref, prescreen=True):
    """连通分量 (从 ref 出发, 只走权重 > 0 的边) + 预筛剔除 + 孤立片放回一条边.
    返回 (comp, drop, rescued, edges); edges 可能是被复制后改了权重的副本."""
    inr = set(secs)
    comp, stack = {ref}, [ref]
    adj = {}
    for (i, j) in edges:
        if i in inr and j in inr:
            adj.setdefault(i, []).append(j)
            adj.setdefault(j, []).append(i)
    while stack:
        s = stack.pop()
        for t in adj.get(s, []):
            if t not in comp:
                comp.add(t)
                stack.append(t)
    drop, tri_info = screen_edges(edges) if prescreen else (set(), {})
    # 权重为 0 的边 (如 NCC≤0 的长程边) 不提供任何约束, 等同于剔除 (brainB 实测: 只剩零权重边的片
    # 让方程组正好奇异, 解出全 NaN)
    drop |= {k for k, v in edges.items() if not (v[1] > 0)}
    # 预筛不能把某片的边剔光 (否则该片位姿无解 → 范数先验把它拉成旋转 0/尺度 1 的垃圾, 实测 6 片):
    # 对没有剩余边的片, 放回它权重最大 (质量最好) 的一条被剔边
    act = {}
    for k in edges:
        if k not in drop and k[0] in comp and k[1] in comp and k[0] != k[1]:
            act[k[0]] = act.get(k[0], 0) + 1
            act[k[1]] = act.get(k[1], 0) + 1
    rescued = []
    for s in sorted(comp):
        if act.get(s, 0) == 0:
            cands = [k for k in drop if s in k and k[0] in comp and k[1] in comp]
            if cands:
                k = max(cands, key=lambda c: edges[c][1])
                if not (edges[k][1] > 0):                   # 只剩零权重边: 给个极小权重让它仍提供弱约束
                    edges = dict(edges); edges[k] = (edges[k][0], 1e-3)
                drop.discard(k)
                rescued.append(k)
    return comp, drop, rescued, edges


def _wrap_deg(d):
    return (d + 180.0) % 360.0 - 180.0


def _rotmat(th_deg):
    th = np.deg2rad(th_deg)
    return np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])


def _mst_angles(ref, keys, edges):
    """最大权重生成树 (从 ref 贪心扩展) 给各片角度初值: P_i ≈ M_ij·P_j ⇒ θ_i = θ_j + rot(M_ij).
    返回 {sec: θ} (度, ref=0)."""
    phi = {k: rot_polar(edges[k][0]) for k in keys}
    th = {ref: 0.0}
    rest = set(keys)
    while rest:
        best = None
        for k in rest:
            i, j = k
            ai, aj = (i in th), (j in th)
            if ai == aj:
                continue
            w = edges[k][1]
            if best is None or w > best[0]:
                best = (w, k, ai)
        if best is None:
            break
        _, k, ai = best
        i, j = k
        if ai:
            th[j] = th[i] - phi[k]
        else:
            th[i] = th[j] + phi[k]
        rest.discard(k)
    return th


def solve_angles(nodes, keys, edges, ref, th0, dth_sched=(180.0, 90.0, 45.0, 20.0, 10.0), iters=6):
    """角度位姿图: θ_i − θ_j ≈ rot(M_ij) (度). 残差按环 (±180°) 取, 所以没有线性化/收敛半径问题;
    IRLS (cauchy) 的尺度 δ 按 dth_sched 退火: 先大 δ 全局收敛 (坏边也参与, 少数服从多数), 再小 δ 把离群边压掉.
    返回 (θ, {边: 环上角度残差}, {边: 最终权重因子})."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    idx = {s: n for n, s in enumerate(nodes)}
    phi = np.array([rot_polar(edges[k][0]) for k in keys])
    w0 = np.array([max(float(edges[k][1]), 0.0) for k in keys])
    rows, cols, vals = [], [], []
    for r, (i, j) in enumerate(keys):
        if i != ref:
            rows.append(r); cols.append(idx[i]); vals.append(1.0)
        if j != ref:
            rows.append(r); cols.append(idx[j]); vals.append(-1.0)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(len(keys), len(nodes)))
    xi = {s: n for n, s in enumerate(nodes + [ref])}          # 取当前角度用的下标 (ref 排在末尾, 恒为 0)
    ia = np.array([xi[i] for i, j in keys])
    ja = np.array([xi[j] for i, j in keys])
    th = dict(th0)
    res = w = None
    for delta in dth_sched:
        for _ in range(iters):
            x = np.array([th.get(s, 0.0) for s in nodes] + [0.0])
            d = x[ia] - x[ja] - phi
            n360 = np.round(d / 360.0)
            res = d - 360.0 * n360
            rhs = phi + 360.0 * n360
            w = w0 * delta * delta / (delta * delta + res * res)
            sw = np.sqrt(w)
            Aw = A.multiply(sw[:, None])
            x = spla.spsolve((Aw.T @ Aw).tocsc() + 1e-9 * sp.eye(len(nodes), format="csc"),
                             Aw.T @ (rhs * sw))
            th = {ref: 0.0}
            for s, q in idx.items():
                th[s] = float(x[q])
    return th, {k: float(r) for k, r in zip(keys, res)}, {k: float(v) for k, v in zip(keys, w / np.maximum(w0, 1e-12))}


def refine_angles_discrete(nodes, keys, edges, ref, th, tol=10.0, delta=10.0, rounds=20, seed=0):
    """角度的离散精化 (防 IRLS 局部极小): 对每片, 用它的每条边预测一个角度 (θ_s = θ_j + rot(M_sj) 或 θ_i − rot(M_is)),
    以 "±tol 内的预测的权重和" 评分, 取最优簇的加权圆均值. IRLS 在 "两条坏相邻边 + 好的长程边" 的片上会停在
    坏盆地里 (离好边 ~170°, cauchy 权重≈0, 再也回不来); 这里直接枚举候选, 多数服从多数. 就地更新, 迭代到不动."""
    inc = {s: [] for s in nodes}
    for k in keys:
        i, j = k
        w = max(float(edges[k][1]), 0.0)
        inc[i].append((j, +1, rot_polar(edges[k][0]), w))   # θ_i = θ_j + φ
        inc[j].append((i, -1, rot_polar(edges[k][0]), w))   # θ_j = θ_i − φ
    rng = np.random.default_rng(seed)
    order = [s for s in nodes if s != ref]
    for _ in range(rounds):
        changed = 0
        for s in rng.permutation(order):
            preds = []
            for (o, sg, phi, w) in inc[s]:
                if o not in th:
                    continue
                preds.append((th[o] + sg * phi, w))
            if not preds:
                continue
            cur = th[s]

            def score(c):
                return sum(w * delta * delta / (delta * delta + _wrap_deg(c - p) ** 2) for p, w in preds)
            best_v, best_c = score(cur), cur
            for p, _ in preds:
                v = score(p)
                if v > best_v + 1e-9:
                    best_v, best_c = v, p
            if abs(_wrap_deg(best_c - cur)) > 1e-6:
                ws = [(w * delta * delta / (delta * delta + _wrap_deg(best_c - p) ** 2), p) for p, w in preds
                      if abs(_wrap_deg(best_c - p)) <= tol]
                a = sum(w_ * np.cos(np.deg2rad(p_)) for w_, p_ in ws)
                b = sum(w_ * np.sin(np.deg2rad(p_)) for w_, p_ in ws)
                th[s] = float(np.degrees(np.arctan2(b, a)))
                changed += 1
        if not changed:
            break
    return th


def parse_trans_w(spec=None):
    """平移求解里每条边按跨度的权重 → callable k→w. 旋转/尺度不受影响 (它们由长程闭环锁死; 长程边的平移
    跟的是模糊后的整体明暗分布, 相对局部结构可能有系统偏差 —— 现在由 scripts/calibrate_edges.py 校准,
    这个权重只作对照实验用: 纯短边平移在脑/胰上会漂). spec (默认读环境变量 VREG_TRANS_W, 空 = 全 1 即原行为):
      "k1" 只有相邻边; "k12" k ≤ 2; "invk" 1/k; 或逗号规则 "2:0.5,ge4:0.1,default:0" (default 先应用).
    """
    import os
    spec = (os.environ.get("VREG_TRANS_W", "") if spec is None else spec).strip()
    if not spec:
        return lambda k: 1.0
    if spec == "k1":
        spec = "1:1,default:0"
    elif spec == "k12":
        spec = "1:1,2:1,default:0"
    elif spec == "invk":
        spec = "inv"
    rules = []
    default = 1.0
    for tok in spec.split(","):
        tok = tok.strip()
        if tok == "inv":
            rules.append(("inv", None, None))
        elif tok.startswith("ge"):
            rules.append(("ge", int(tok[2:].split(":")[0]), float(tok.split(":")[1])))
        elif tok.startswith("default:"):
            default = float(tok.split(":")[1])
        else:
            k, w = tok.split(":")
            rules.append(("eq", int(k), float(w)))

    def fw(k):
        w = default
        for typ, kk, ww in rules:
            if typ == "inv":
                w = 1.0 / max(k, 1)
            elif typ == "ge" and k >= kk:
                w = ww
            elif typ == "eq" and k == kk:
                w = ww
        return w
    return fw


def solve_poses(secs, edges, ref, iters=20, huber=10.0, rings=((350.0, 6), (600.0, 6)), loss="cauchy",
                w_norm=1e4, prescreen=False, w_prior=1e-5, method="rot", dth_out=45.0,
                dth_sched=((180.0, 90.0, 45.0, 20.0), (10.0, 5.0, 2.5)), c=(768.0, 768.0), trans_w=None):
    """解所有片的绝对相似变换 P_s (ref 帧 → 片 s 帧, 2x3). edges: {(i,j): (M_ij 2x3, weight)}.
    返回 ({sec: P_s}, {(i,j): 平均残差 px}, {(i,j): 最终权重}).

    method="rot" (默认, 2026-12-11) —— 旋转优先, 三步:
      ① 角度: solve_angles (环上残差 + δ 退火, 初值 = 最大权重生成树). P_i ≈ M_ij·P_j 的旋转部分与平移无关,
         先单独解出来; 整块偏 100-180° 也能解 (旧的全线性 (a,b) 参数化靠线性化点逐步挪, 每轮转不动多少,
         brainB 断点处只纠正了一半).
      ② 尺度: solve_logscale (不变).
      ③ 平移: 旋转/尺度固定后平移约束是线性的 → IRLS/cauchy (δ = huber px); 角度残差 > dth_out 的边不参与
         (旋转错的边平移也没意义). 弱先验 (w_prior=1e-5, 只防奇异): 每片的画布中心在 ref 帧仍是画布中心
         (各片原始图都已质心居中; 这个先验对角度不变, 不会像平移先验那样把弱约束段带偏. 不能取大: 先验与
         被救回的弱边 (1e-3) 同量级时会正反馈 —— 先验把片拉离弱边 → 弱边残差变大 → cauchy 权重跌 → 先验赢).
      trans_w (默认读 VREG_TRANS_W, 见 parse_trans_w): 平移阶段每条边再乘一个按跨度的权重 (对照实验用).
    method="lin": 旧的全线性 (a,b) 求解器 (_solve_lin), 留作对照.
    prescreen (默认 False): 三角一致性预筛 (_prep_edges). 旋转优先的求解器靠 IRLS 剔离群边; brainB 上三角形预筛
    会把 45% 的边剔掉 (坏边多时几乎每个三角形都不一致, 好边也被连坐), 所以默认不筛 —— 筛选对解的影响见
    scripts/analysis/diag_screen_check.py. 参考片 P_ref = I; 只解与 ref 连通的片."""
    if method == "lin":
        return _solve_lin(secs, edges, ref, iters=iters, huber=huber, rings=rings, loss=loss,
                          w_norm=w_norm, prescreen=prescreen, w_prior=w_prior)
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    comp, drop, rescued, edges = _prep_edges(secs, edges, ref, prescreen=prescreen)
    keys = [k for k in edges if k[0] in comp and k[1] in comp and k[0] != k[1] and k not in drop]
    global LAST_SCREEN
    LAST_SCREEN = {"dropped": len(drop), "rescued": rescued, "n_edges": len(edges), "scale_fixed": [],
                   "rot_outliers": []}
    if not keys:
        return {}, {}, {}
    th0 = _mst_angles(ref, keys, edges)
    nodes = sorted(th0)
    keys = [k for k in keys if k[0] in th0 and k[1] in th0]
    coarse_sched, fine_sched = dth_sched
    th, ares, aw = solve_angles(nodes, keys, edges, ref, th0, dth_sched=coarse_sched)
    th = refine_angles_discrete(nodes, keys, edges, ref, th)
    th, ares, aw = solve_angles(nodes, keys, edges, ref, th, dth_sched=fine_sched)
    LAST_SCREEN["angle_res"] = ares
    scale = solve_logscale(secs, {k: edges[k] for k in keys}, ref)
    # ---- ③ 平移 ----
    S = _samples(rings)                                   # (K,3)
    idx = {s: n for n, s in enumerate(nodes)}
    L = {s: scale.get(s, 1.0) * _rotmat(th[s]) for s in nodes}
    use = [k for k in keys if abs(ares[k]) <= dth_out]
    LAST_SCREEN["rot_outliers"] = [k for k in keys if abs(ares[k]) > dth_out]
    rows, cols, vals, rhs0, lin = [], [], [], [], []
    r = 0
    for k in use:
        i, j = k
        Me = edges[k][0]
        rws = []
        for p in S:
            const = Me[:, :2] @ (L[j] @ p[:2]) - L[i] @ p[:2] + Me[:, 2]
            for a in range(2):
                if i != ref:
                    rows.append(r); cols.append(2 * idx[i] + a); vals.append(1.0)
                if j != ref:
                    for b in range(2):
                        rows.append(r); cols.append(2 * idx[j] + b); vals.append(-Me[a, b])
                rhs0.append(const[a])            # ref 片的 t≡0: 只是去掉对应的未知量, 右端不变
                rws.append(r)
                r += 1
        lin.append(rws)
    # 弱先验: s_s·R_s·c + t_s = c
    cc = np.array(c)
    pr, pc, pv, pb = [], [], [], []
    rr = 0
    sq = np.sqrt(w_prior)
    for s in nodes:
        if s == ref:
            continue
        base = 2 * idx[s]
        rc = L[s] @ cc
        for a in range(2):
            pr.append(rr); pc.append(base + a); pv.append(sq); pb.append(sq * (cc[a] - rc[a]))
            rr += 1
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, 2 * len(nodes)))
    b0 = np.array(rhs0)
    Ap = sp.csr_matrix((pv, (pr, pc)), shape=(rr, 2 * len(nodes)))
    tw = trans_w if trans_w is not None else parse_trans_w()
    LAST_SCREEN["trans_w"] = {k: tw(k) for k in sorted(set(b - a for a, b in use))}
    row_w = np.ones(r)
    for k, rws in zip(use, lin):
        row_w[rws] = edges[k][1] * tw(k[1] - k[0])
    w = {k: 1.0 for k in use}
    t = None
    for _ in range(iters):
        sw = np.sqrt(row_w)
        for k, rws in zip(use, lin):
            sw[rws] = np.sqrt(row_w[rws] * w[k])
        Aw = A.multiply(sw[:, None])
        x = spla.spsolve((Aw.T @ Aw + Ap.T @ Ap + 1e-9 * sp.eye(2 * len(nodes), format="csc")).tocsc(),
                         Aw.T @ (b0 * sw) + Ap.T @ np.array(pb))
        t = {s: x[2 * idx[s]:2 * idx[s] + 2] for s in nodes}
        t[ref] = np.zeros(2)
        if _DBG:
            _DBG.setdefault("t_hist", []).append({s: t[s].copy() for s in nodes})
        for k in use:
            i, j = k
            Me = edges[k][0]
            e = np.linalg.norm((S[:, :2] @ L[i].T + t[i]) - ((S[:, :2] @ L[j].T + t[j]) @ Me[:, :2].T + Me[:, 2]),
                               axis=1)
            er = float(e.mean())
            w[k] = (huber * huber / (huber * huber + er * er)) if loss == "cauchy" else min(1.0, huber / max(er, 1e-6))
    P = {ref: np.hstack([np.eye(2), np.zeros((2, 1))])}
    for s in nodes:
        P[s] = np.hstack([L[s], np.asarray(t[s])[:, None]])
    res = {}
    for k in keys:
        i, j = k
        Me = edges[k][0]
        e = np.linalg.norm(S @ P[i].T - (S @ P[j].T @ Me[:, :2].T + Me[:, 2]), axis=1)
        res[k] = float(e.mean())
    # 尺度离谱的片 (只剩垃圾边): 尺度归一到 1, 保持中心位置和旋转不变
    LAST_SCREEN["scale_fixed"] = []
    c3 = np.array([c[0], c[1], 1.0])
    for s in P:
        sc_ = float(np.sqrt(abs(np.linalg.det(P[s][:, :2]))))
        if not (0.5 <= sc_ <= 1.6):                    # brainA 真实尺度趋势到 0.69, 下限不能高
            L1 = P[s][:, :2] / sc_
            ctr = P[s] @ c3
            P[s] = np.hstack([L1, (ctr - L1 @ c3[:2])[:, None]])
            LAST_SCREEN["scale_fixed"].append((s, round(sc_, 3)))
    return P, res, {k: w.get(k, 0.0) for k in keys}


def _solve_lin(secs, edges, ref, iters=20, huber=10.0, rings=((350.0, 6), (600.0, 6)), loss="cauchy",
               w_norm=1e4, prescreen=True, w_prior=1e-3):
    """旧求解器 (2026-12-10): 全线性 (a,b) 参数化 + 线性化的单位范数先验. 留作对照, 见 solve_poses(method="lin")."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    comp, drop, rescued, edges = _prep_edges(secs, edges, ref, prescreen)
    global LAST_SCREEN
    LAST_SCREEN = {"dropped": len(drop), "rescued": rescued, "n_edges": len(edges)}
    idx = {s: n for n, s in enumerate(sorted(comp - {ref}))}
    keys = [k for k in edges if k[0] in comp and k[1] in comp and k[0] != k[1] and k not in drop]
    if not keys:
        return {}, {}, {}
    scale = solve_logscale(secs, {k: edges[k] for k in keys}, ref)
    S = _samples(rings)                                  # (K,3)
    I = np.hstack([np.eye(2), np.zeros((2, 1))])
    cols_per = 4                                         # a, b, tx, ty
    rows, cols, vals, lin, rhs0 = [], [], [], [], []
    r = 0
    for k in keys:
        i, j = k
        Me = edges[k][0]
        si, sj = scale.get(i, 1.0), scale.get(j, 1.0)
        rws = []
        for p in S:
            for a in range(2):
                const = 0.0
                if i != ref:
                    base = idx[i] * cols_per
                    rows += [r, r, r]
                    # L_i[0,:]·p = s(a p0 − b p1);  L_i[1,:]·p = s(b p0 + a p1)
                    cols += [base, base + 1, base + 2 + a]
                    vals += [si * p[a], si * p[1 - a] * (1 if a == 1 else -1), 1.0]
                else:
                    const -= p[a]
                if j != ref:
                    const += Me[a, 2]
                    base = idx[j] * cols_per
                    # −Σ_b Me[a,b]·L_j[b,:]·p
                    ca = -(Me[a, 0] * sj * p[0] + Me[a, 1] * sj * p[1])
                    cb = Me[a, 0] * sj * p[1] - Me[a, 1] * sj * p[0]
                    rows += [r, r, r, r]
                    cols += [base, base + 1, base + 2, base + 3]
                    vals += [ca, cb, -Me[a, 0], -Me[a, 1]]
                else:
                    const += Me[a, 0] * p[0] + Me[a, 1] * p[1] + Me[a, 2]
                rhs0.append(const)
                rws.append(r)
                r += 1
        lin.append(rws)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, len(idx) * cols_per))
    b0 = np.array(rhs0)
    if _DBG:
        _DBG.update(A=A, b0=b0, keys=list(keys), scale=dict(scale), idx=dict(idx), S=S)
    nvar = len(idx) * cols_per
    secs_v = sorted(idx)
    # 旋转线性化点的初值取链乘积的旋转 (相邻边旋转累加; 平移漂了没关系, 角度离真值近).
    # 从 (1,0) 起步的话线性化每次最多转 90°, 大角度收敛慢甚至卡住
    chain0 = chain_affine(ref, sorted(comp), {k: {"M": edges[k][0]} for k in keys if k[1] - k[0] == 1})
    v0 = {s: ((np.cos(np.deg2rad(rot(chain0[s]))), np.sin(np.deg2rad(rot(chain0[s])))) if s in chain0
              else (1.0, 0.0)) for s in secs_v}         # 当前旋转单位向量 (线性化点)
    P, res, w = None, {}, {k: 1.0 for k in keys}
    row_w = np.ones(r)
    for k_, rws in zip(keys, lin):
        row_w[rws] = edges[k_][1]
    for _ in range(iters):
        sw = np.sqrt(row_w)
        for k_, rws in zip(keys, lin):
            sw[rws] = np.sqrt(row_w[rws] * w[k_])
        Aw = A.multiply(sw[:, None])
        # 单位范数先验行 (线性化): a0·a + b0·b = (|v0|²+1)/2, 对非参考片的每个未知量
        pr, pc, pv, pb = [], [], [], []
        rr = 0
        sq = np.sqrt(w_norm)
        for s in secs_v:
            va, vb = v0[s]                              # 注意别用 b0: 那是右端向量的名字 (踩过)
            base = idx[s] * cols_per
            pr += [rr, rr]; pc += [base, base + 1]; pv += [sq * va, sq * vb]
            pb.append(sq * (va * va + vb * vb + 1.0) / 2.0)
            rr += 1
        Ap = sp.csr_matrix((pv, (pr, pc)), shape=(rr, nvar))
        # 链先验行 (很弱): 每片画布中心的位置向链乘积靠拢 —— 对 "绕中心旋转" 不敏感, 所以不会像
        # 平移先验那样把弱约束段的旋转带偏 (合成测试里平移先验让整块转了 80°).
        # 好边权重 ≥0.1, 0.01 可忽略; 一片只剩垃圾边时它保证平移列非奇异, 解退化为链乘积
        pr2, pc2, pv2, pb2 = [], [], [], []
        rr2 = 0
        sq2 = np.sqrt(w_prior)
        cc = np.array([768.0, 768.0])
        for s in secs_v:
            base = idx[s] * cols_per
            ch_s = chain0[s] if s in chain0 else I                 # 链断开处: 退回恒等
            target = ch_s @ np.append(cc, 1.0)
            si_ = scale.get(s, 1.0)
            for comp_ in range(2):
                # (L_s·cc)_comp + t_comp,  L_s = s·[[a, -b],[b, a]]
                pr2 += [rr2, rr2, rr2]
                if comp_ == 0:
                    pc2 += [base, base + 1, base + 2]
                    pv2 += [sq2 * si_ * cc[0], -sq2 * si_ * cc[1], sq2]
                else:
                    pc2 += [base, base + 1, base + 3]
                    pv2 += [sq2 * si_ * cc[1], sq2 * si_ * cc[0], sq2]
                pb2.append(sq2 * target[comp_])
                rr2 += 1
        Ap2 = sp.csr_matrix((pv2, (pr2, pc2)), shape=(rr2, nvar))
        Aw = sp.vstack([Aw, Ap, Ap2], format="csr")
        bw = np.concatenate([b0 * sw, np.array(pb), np.array(pb2)])
        x = spla.spsolve((Aw.T @ Aw).tocsc() + 1e-9 * sp.eye(nvar, format="csc"), Aw.T @ bw)
        if _DBG:
            _DBG.setdefault('xs', []).append(x.copy())
            _DBG.setdefault('Aw', Aw.tocsr().copy()); _DBG.setdefault('bw', bw.copy())
        P = {ref: I}
        for s, q in idx.items():
            a_, b_, tx, ty = x[q * cols_per:q * cols_per + 4]
            nrm_ = np.hypot(a_, b_)
            v0[s] = (a_ / nrm_, b_ / nrm_)
            P[s] = np.hstack([scale.get(s, 1.0) * np.array([[a_, -b_], [b_, a_]]), [[tx], [ty]]])
        res = {}
        for k in keys:
            i, j = k
            Me = edges[k][0]
            e = np.linalg.norm(S @ P[i].T - (S @ P[j].T @ Me[:, :2].T + Me[:, 2]), axis=1)
            res[k] = float(e.mean())
            w[k] = (huber * huber / (huber * huber + res[k] * res[k])) if loss == "cauchy" \
                else min(1.0, huber / max(res[k], 1e-6))
    # 尺度离谱的片 (只剩垃圾边, brainB 实测有解到 4.6 的): 尺度归一到 1, 保持中心位置和旋转不变
    LAST_SCREEN["scale_fixed"] = []
    cc = np.array([768.0, 768.0, 1.0])
    for s in P:
        sc_ = np.sqrt(abs(np.linalg.det(P[s][:, :2])))
        if not (0.5 <= sc_ <= 1.6):                    # brainA 真实尺度趋势到 0.69, 下限不能高
            L1 = P[s][:, :2] / sc_
            ctr = P[s] @ cc
            P[s] = np.hstack([L1, (ctr - L1 @ cc[:2])[:, None]])
            LAST_SCREEN["scale_fixed"].append((s, round(float(sc_), 3)))
    return P, res, w


def chain_affine(ref, secs, pairs):
    """纯顺序复合的绝对仿射 {sec: A_s (2x3, ref 帧 → 片 s 帧)}, 只用相邻对的 M (pairs 可为轻量字典).
    前向: A_j = M_ij⁻¹·A_i; 逆向: A_i = M_ij·A_j. 与 stackwise.compose_all 的仿射部分一致."""
    A = {ref: np.eye(3)}
    pos, cur = ref, np.eye(3)
    while True:
        nxt = SW._next_key(pairs, pos, +1)
        if nxt is None:
            break
        j, p = nxt
        cur = np.linalg.inv(to3(p["M"])) @ cur
        A[j] = cur.copy()
        pos = j
    pos, cur = ref, np.eye(3)
    while True:
        prv = SW._next_key(pairs, pos, -1)
        if prv is None:
            break
        i, p = prv
        cur = to3(p["M"]) @ cur
        A[i] = cur.copy()
        pos = i
    return {s: A[s][:2] for s in A}


def drift_rows(P, chain, ref, c=(768.0, 768.0)):
    """位姿图解 vs 链乘积: 每片绝对仿射的旋转/尺度/中心位置差 (沿 z 的漂移曲线). [(sec, rot, scale, Δrot, Δscale, Δc)]"""
    c = np.array([c[0], c[1], 1.0])
    rows = []
    for s in sorted(P):
        rot_s = rot(P[s])
        sc_s = np.sqrt(abs(np.linalg.det(P[s][:, :2])))
        if s in chain:
            Ac = chain[s]
            d = (rot_s - rot(Ac), sc_s / np.sqrt(abs(np.linalg.det(Ac[:, :2]))) - 1.0,
                 float(np.linalg.norm(P[s] @ c - Ac @ c)))
        else:
            d = (np.nan, np.nan, np.nan)
        rows.append((s, rot_s, sc_s) + d)
    return rows
