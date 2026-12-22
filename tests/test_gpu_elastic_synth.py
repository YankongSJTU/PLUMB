# -*- coding: utf-8 -*-
"""vreg/gpu_elastic.py 单元测试 + 合成真值恢复测试 + 可选真实 3072 切片 benchmark.
用法 (A800 节点):
  python -I tests/test_gpu_elastic_synth.py [--real-data brainA --sec 219]
"""
import sys
import time
import argparse
from pathlib import Path

import numpy as np
import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vreg import gpu_elastic as GE
from vreg import elastic as EL
from vreg import qc as QC


def test_warp_equiv(device):
    rng = np.random.default_rng(0)
    H, W = 512, 640
    # 1) 线性坐标图: 检验像素坐标精确一致 (排除 cv2.remap 1/32 子像素查表在白噪声上的放大)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img_lin = 0.2 * xx + 0.15 * yy + 20.0
    # 2) 光滑自然图
    img_sm = cv2.GaussianBlur(rng.integers(30, 230, size=(H, W)).astype(np.float32), (0, 0), 2.0)
    u = rng.normal(0, 8.0, size=(H, W, 2)).astype(np.float32)
    u[..., 0] = cv2.GaussianBlur(u[..., 0], (0, 0), 12.0)
    u[..., 1] = cv2.GaussianBlur(u[..., 1], (0, 0), 12.0)
    t_u = torch.from_numpy(u).permute(2, 0, 1).unsqueeze(0).to(device)

    for tag, img, tol in [("linear", img_lin, 0.05), ("smooth", img_sm, 0.5)]:
        cv_w = EL.warp_by_disp(img, u, border=240.0)
        t_img = torch.from_numpy(img).to(device).view(1, 1, H, W)
        pt_w = GE.warp_tensor(t_img, t_u, mode="bilinear", pad_val=240.0)[0, 0].cpu().numpy()
        # 在严格落在画布内部的像素上比对 (排除出界边界处两种库对半出界像素插值的细微差异)
        sx = xx + u[..., 0]
        sy = yy + u[..., 1]
        inside = (sx >= 1) & (sx <= W - 2) & (sy >= 1) & (sy <= H - 2)
        diff = np.abs(cv_w[inside] - pt_w[inside])
        print(f"[test_warp_equiv:{tag}] max_diff={diff.max():.5f}, p99_diff={np.percentile(diff, 99):.5f}, med={np.median(diff):.5f}")
        assert diff.max() < tol, f"warp 不一致 ({tag}): {diff.max()}"


def test_bspline_and_svf(device):
    H, W, stride = 1024, 1024, 32
    gh, gw = GE.bspline_grid_shape((H, W), stride)
    # 1) 常值场 partition-of-unity 检验
    c = torch.zeros((1, 2, gh, gw), device=device)
    c[:, 0] = 7.25
    c[:, 1] = -3.5
    v = GE.bspline_upsample_2d(c, (H, W), stride)
    err_x = (v[:, 0] - 7.25).abs().max().item()
    err_y = (v[:, 1] + 3.5).abs().max().item()
    print(f"[test_bspline] const_err=({err_x:.2e}, {err_y:.2e})")
    assert err_x < 1e-5 and err_y < 1e-5

    # 2) 大振幅随机速度场经 SVF 积分后仍保持 0 折叠
    torch.manual_seed(42)
    c_rand = torch.randn((1, 2, gh, gw), device=device) * 18.0
    v_rand = GE.bspline_upsample_2d(c_rand, (H, W), stride)
    u = GE.svf_integrate(v_rand, n_steps=6)
    det = GE.jacobian_det_torch(u)
    fold = float((det <= 0).float().mean().item())
    print(f"[test_svf] |v|max={v_rand.abs().max().item():.1f}px |u|max={u.abs().max().item():.1f}px "
          f"det_min={det.min().item():.4f} fold={fold:.6f}")
    assert fold == 0.0, f"SVF 出现折叠: {fold}"


def _make_synth_histology(H=1024, W=1024, seed=7):
    """合成带脑室/纤维纹理/多尺度血管截面 (直径 10-40px) 的仿 H&E 切片."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = W / 2.0, H / 2.0
    # 组织椭圆轮廓
    r = ((xx - cx) / (W * 0.40)) ** 2 + ((yy - cy) / (H * 0.36)) ** 2
    tissue = (r < 1.0).astype(np.uint8) * 255

    # 背景 240, 组织底色 ~205 + 大尺度解剖分区纹理 (皮层/白质)
    base = np.full((H, W), 205.0, np.float32)
    low = cv2.GaussianBlur(rng.normal(0, 320.0, (H, W)).astype(np.float32), (0, 0), 28.0)
    mid = cv2.GaussianBlur(rng.normal(0, 140.0, (H, W)).astype(np.float32), (0, 0), 7.0)
    fine = cv2.GaussianBlur(rng.normal(0, 35.0, (H, W)).astype(np.float32), (0, 0), 2.0)
    img = base + low + mid + fine

    # 80 个不同直径 (6-20px 半径) 的血管截面 (暗壁+亮腔 或 暗血栓斑)
    for k in range(80):
        vx = rng.uniform(W * 0.18, W * 0.82)
        vy = rng.uniform(H * 0.18, H * 0.82)
        if ((vx - cx) / (W * 0.36)) ** 2 + ((vy - cy) / (H * 0.32)) ** 2 >= 1.0:
            continue
        rad = rng.uniform(6.0, 20.0)
        d2 = (xx - vx) ** 2 + (yy - vy) ** 2
        if k % 2 == 0:
            # 暗壁 + 浅腔 (灌注血管)
            ring = np.exp(-0.5 * ((np.sqrt(d2) - rad) / 2.2) ** 2)
            lumen = d2 < (rad * 0.72) ** 2
            img = img - 35.0 * ring + 22.0 * lumen
        else:
            # 暗斑结构
            img = img - 40.0 * np.exp(-0.5 * d2 / (rad * 0.55) ** 2)

    img = np.where(tissue > 0, np.clip(img, 60, 232), 240.0).astype(np.uint8)
    return img, tissue


def test_synth_recovery(device):
    H, W = 1024, 1024
    T, tis_T = _make_synth_histology(H, W, seed=7)

    # 构造已知真值微分同胚形变 u_gt (A_true(x) 经过逆形变得到 A, 使 A(x + u_gt(x)) == T(x))
    # 更直接: 令 v_gt 光滑多尺度速度场, 令 u_fwd = exp(-v_gt) 生成变形图 A(y) = T(y + u_fwd(y)),
    # 则精确逆形变 u_gt = exp(+v_gt) 满足 A(x + u_gt(x)) = T(x + u_gt(x) + u_fwd(x + u_gt(x))) = T(x)!
    torch.manual_seed(123)
    gh1, gw1 = GE.bspline_grid_shape((H, W), 128)
    gh2, gw2 = GE.bspline_grid_shape((H, W), 40)
    c1 = torch.randn((1, 2, gh1, gw1), device=device) * 14.0
    c2 = torch.randn((1, 2, gh2, gw2), device=device) * 7.0
    # 边界清零避免组织跑出画布
    c1[:, :, :2, :] = c1[:, :, -2:, :] = c1[:, :, :, :2] = c1[:, :, :, -2:] = 0
    c2[:, :, :2, :] = c2[:, :, -2:, :] = c2[:, :, :, :2] = c2[:, :, :, -2:] = 0
    v_gt = GE.bspline_upsample_2d(c1, (H, W), 128) + GE.bspline_upsample_2d(c2, (H, W), 40)
    u_gt_t = GE.svf_integrate(v_gt, n_steps=7)
    u_inv_t = GE.svf_integrate(-v_gt, n_steps=7)

    T_t = torch.from_numpy(T.astype(np.float32)).to(device).view(1, 1, H, W)
    tis_t = torch.from_numpy((tis_T > 0).astype(np.float32)).to(device).view(1, 1, H, W)
    A_clean = GE.warp_tensor(T_t, u_inv_t, mode="bilinear", pad_val=240.0)[0, 0].cpu().numpy()
    tis_A = (GE.warp_tensor(tis_t, u_inv_t, mode="nearest", pad_val=0.0)[0, 0].cpu().numpy() > 0.5).astype(np.uint8) * 255

    # 模拟真实 H&E 切片的片间差异: 局部亮度梯度 + 对比度缩放 + 横向扫描条纹 + 高斯噪声
    rng = np.random.default_rng(99)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    illum = 12.0 * np.sin(xx / 280.0) - 8.0 * (yy / H - 0.5)
    stripe = (rng.normal(0, 3.5, size=(H, 1))).astype(np.float32)
    noise = rng.normal(0, 4.0, size=(H, W)).astype(np.float32)
    A_deg = np.where(tis_A > 0, np.clip((A_clean - 200.0) * 1.15 + 195.0 + illum + stripe + noise, 40, 232), 240.0).astype(np.uint8)

    u_gt = u_gt_t[0].permute(1, 2, 0).cpu().numpy()
    # 验证逆形变自洽性
    chk = GE.warp_tensor(GE.warp_tensor(T_t, u_inv_t, pad_val=240.0), u_gt_t, pad_val=240.0)
    self_err = float((chk[0, 0].cpu().numpy() - T)[tis_T > 0].std())

    # 运行 GPU 弹性配准恢复
    stages = (
        GE.StageSpec(ds=2, stride=64, iters=60, wins=(21,), lr=1.0),
        GE.StageSpec(ds=1, stride=40, iters=60, wins=(31,), lr=0.8),
        GE.StageSpec(ds=1, stride=24, iters=60, wins=(19, 39), lr=0.5),
    )
    u_est, info = GE.refine_slice_gpu(T, A_deg, tis_T > 0, tis_A > 0, device=device, stages=stages)

    # 在内部组织 (腐蚀 24px 排除边缘效应) 上评估真值恢复误差
    m_inner = cv2.erode(tis_T, np.ones((49, 49), np.uint8)) > 0
    init_err = np.linalg.norm(u_gt[m_inner], axis=-1)
    res_err = np.linalg.norm((u_est - u_gt)[m_inner], axis=-1)
    _, _, _, fold_cv = QC.jacobian_stats(u_est, tis_T)
    print(f"[test_synth_recovery] self_err={self_err:.2f} | time={info['elapsed']:.2f}s")
    print(f"  gt |u|:  med={np.median(init_err):.2f}px  p90={np.percentile(init_err, 90):.2f}px  p99={np.percentile(init_err, 99):.2f}px")
    print(f"  res err: med={np.median(res_err):.2f}px  p90={np.percentile(res_err, 90):.2f}px  p99={np.percentile(res_err, 99):.2f}px")
    print(f"  ncc_b15: {info['ncc0_b15']:.4f} -> {info['ncc1_b15']:.4f} | jac_min={info['jac_min']:.3f} fold_torch={info['fold_frac']:.6f} fold_cv={fold_cv:.6f}")
    assert np.median(res_err) < 1.0, f"真值恢复误差过大: med={np.median(res_err):.2f}px"
    assert info["fold_frac"] == 0.0 and fold_cv == 0.0, f"出现折叠: {info['fold_frac']} / {fold_cv}"


def test_real_slice_bench(device, data_dir, sec):
    from vreg import hires as HR
    import run_stack as RS

    d = Path(data_dir)
    # 1) 验证 grid_x2 (2*g vs 2*g+0.5) 与 1536 渲染图的对齐
    g15 = np.load(str(d / "stack_gw" / "grids" / f"grid_{sec:04d}.npz"))["grid"].astype(np.float32)
    img15 = RS.load_gray(d, sec, 1536)
    w15 = cv2.remap(img15, g15[..., 0], g15[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=240)
    s2 = HR.load_x2(d, sec, 1536)
    g2_a = HR.grid_x2(g15)
    # 精确像素中心映射: 1536 网格坐标 g 映到 3072 画布坐标 2*g + 0.5, 采样位置 u=(x+0.5)/2 - 0.5
    u = (np.arange(3072, dtype=np.float32) + 0.5) / 2.0 - 0.5
    mx, my = np.meshgrid(u, u)
    g2_b = np.stack([
        cv2.remap(g15[..., 0], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * 2.0 + 0.5,
        cv2.remap(g15[..., 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * 2.0 + 0.5,
    ], axis=-1)
    w30_a = cv2.resize(HR.warp_x2(s2["gray"], g2_a), (1536, 1536), interpolation=cv2.INTER_AREA)
    w30_b = cv2.resize(HR.warp_x2(s2["gray"], g2_b), (1536, 1536), interpolation=cv2.INTER_AREA)
    m = w15 < 225
    print(f"[grid_x2 check sec {sec}] MAE(2*g)={np.abs(w30_a.astype(float)-w15)[m].mean():.3f}  "
          f"MAE(2*g+0.5)={np.abs(w30_b.astype(float)-w15)[m].mean():.3f}")

    # 2) 构建 5 片窗口的邻居模板, 实测 3072 单片耗时与精度
    neigh_secs = [sec - 2, sec - 1, sec + 1, sec + 2]
    ws = [1.0, 1.5, 1.5, 1.0]
    imgs, vms = {}, {}
    for s in [sec] + neigh_secs:
        sc = HR.load_x2(d, s, 1536)
        gg = HR.grid_x2(np.load(str(d / "stack_gw" / "grids" / f"grid_{s:04d}.npz"))["grid"].astype(np.float32))
        imgs[s] = HR.warp_x2(sc["gray"], gg)
        vms[s] = HR.warp_x2(sc["tissue"], gg, border=0, interp=cv2.INTER_NEAREST) > 0

    num = np.zeros((3072, 3072), np.float64)
    den = np.zeros((3072, 3072), np.float64)
    for wj, ns in zip(ws, neigh_secs):
        num += wj * np.where(vms[ns], imgs[ns].astype(np.float64), 0.0)
        den += wj * vms[ns]
    valid_T = den > 0.5 * sum(ws)
    T = np.clip(num / np.maximum(den, 1e-6), 0, 255).astype(np.uint8)
    A = imgs[sec]
    valid_A = vms[sec]

    # 预热一次消除 CUDA kernel 初始化时间
    _ = GE.refine_slice_gpu(T, A, valid_T, valid_A, device=device,
                            stages=(GE.StageSpec(ds=2, stride=64, iters=5, wins=(25,), lr=1.0),))
    torch.cuda.synchronize()

    configs = [
        ("default_clean", "2:64:60:25:1.0,1:48:60:35:0.8,1:24:60:19+39:0.5", 0.25, 0.05, 0.002, 0.0),
        ("bend035", "2:64:60:25:1.0,1:48:60:35:0.8,1:24:60:19+39:0.5", 0.35, 0.05, 0.002, 0.0),
    ]
    for name, spec, rb, rg, rd, rm in configs:
        torch.cuda.reset_peak_memory_stats(device)
        u, info = GE.refine_slice_gpu(T, A, valid_T, valid_A, device=device,
                                      stages=GE.parse_stages(spec), reg_bend=rb, reg_grad=rg,
                                      reg_disp=rd, reg_mask=rm)
        mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        mag = np.linalg.norm(u, axis=-1)
        A2 = EL.warp_by_disp(A, u, border=240)
        V2 = EL.warp_by_disp(valid_A.astype(np.uint8) * 255, u, interp=cv2.INTER_NEAREST, border=0) > 0
        # 独立看与前后相邻片 (s-1, s+1) 的染色组织内细尺度 NCC
        nb_b = np.mean([HR.ncc_masked(A, imgs[ns], (A < 225) & (imgs[ns] < 225), 1.5) for ns in (sec - 1, sec + 1)])
        nb_a = np.mean([HR.ncc_masked(A2, imgs[ns], (A2 < 225) & (imgs[ns] < 225), 1.5) for ns in (sec - 1, sec + 1)])
        st_p = np.percentile(mag[A < 225], [50, 95, 99])
        print(f"[real sec {sec} {name:14s}] t={info['elapsed']:.2f}s mem={mem_gb:.2f}GB | "
              f"adj_b15 {nb_b:.4f}->{nb_a:.4f} ({nb_a-nb_b:+.4f}) | "
              f"all_max={mag.max():.1f} p99={info['u_p99']:.1f} | "
              f"stain p50/95/99={st_p[0]:.1f}/{st_p[1]:.1f}/{st_p[2]:.1f}px | "
              f"jac_min={info['jac_min']:.3f} p1={info['jac_p1']:.3f} fold={info['fold_frac']:.6f}")
        if name == "default_clean":
            im7 = cv2.cvtColor(cv2.resize(A, (768, 768), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
            hm = cv2.applyColorMap(np.clip(cv2.resize(mag, (768, 768)) / 48.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
            Path("qc").mkdir(exist_ok=True)
            cv2.imwrite(f"qc/u_mag_{sec}_clean.png", np.hstack([im7, cv2.addWeighted(im7, 0.55, hm, 0.45, 0)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-data", default=None)
    ap.add_argument("--sec", type=int, default=219)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")
    test_warp_equiv(device)
    test_bspline_and_svf(device)
    test_synth_recovery(device)
    if a.real_data:
        test_real_slice_bench(device, a.real_data, a.sec)
    print("ALL TESTS PASSED.")


if __name__ == "__main__":
    main()
