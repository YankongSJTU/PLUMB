# -*- coding: utf-8 -*-
"""生成开箱即用的标准 3D 医学影像与 3D 血管骨架交付包 (deliverables/<dataset>/).

基于最终 4096×4096 全彩 H&E RGB 对齐栈 (export_hr_vsal_4096_rgb) 与 3D 血管轨迹 (tracks_hr_vsal.json),
统一在同一体素坐标系 (X, Y ∈ [0, size-1], Z ∈ [0, N-1], 默认 size=1024, spacing=(1,1,1)) 下生成:
  1) volume_1024_rgb.tif       — 多页 RGB 3D TIFF 堆叠 (Fiji / Napari / 3D Slicer 直接打开)
  2) volume_1024_gray.nii.gz   — 3D 灰度 NIfTI-1 (3D Slicer / ITK-SNAP / Napari)
  3) vessels_label_1024.nii.gz — 3D 血管轨迹实例体素标签 NIfTI-1 (uint16, 每根血管独立 ID)
  4) vessels_centerlines.vtk   — VTK PolyData 3D 血管中心线 (带 radius / track_length / track_id / sigma_lat)
  5) vessels_tubes.obj         — Wavefront 3D 管状表面网格 (按真实半径扫掠, Blender/MeshLab/3D Slicer/Windows 3D 可直接打开)
  6) vessels_tracks.csv        — 全量 3D 血管逐层坐标表 (含 1024 与 4096 像素坐标)
  7) README_3D.txt             — 坐标系约定与各软件一键打开指南

用法:
  python -X utf8 scripts/export_3d_deliverables.py --dataset pancreas \
      --rgb-dir runs/pancreas/export_hr_vsal_4096_rgb \
      --tracks runs/vessel_eval/pancreas_vsal/tracks_hr_vsal.json \
      --out deliverables/pancreas --size 1024 --workers 4
"""
import sys
import csv
import json
import time
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cv2
import tifffile
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).parent))
from vreg.imio import imread


def load_rgb_stack_resized(rgb_dir: Path, secs, size: int = 1024, workers: int = 4):
    """多线程将 4096 RGB PNG 抗混叠降采样到 (N, size, size, 3) RGB uint8."""
    def _one(s):
        p = rgb_dir / f"sec_{s:04d}.png"
        bgr = imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            return np.full((size, size, 3), 240, np.uint8)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != size or rgb.shape[1] != size:
            rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
        return rgb

    with ThreadPoolExecutor(max_workers=workers) as ex:
        imgs = list(ex.map(_one, secs))
    return np.stack(imgs, axis=0)


def map_coord_2048(val: float, target_size: int) -> float:
    """将 2048 画布像素中心坐标精确映射到 target_size 画布像素中心."""
    scale = target_size / 2048.0
    return (val + 0.5) * scale - 0.5


def build_vessel_label_volume(tracks, n_z: int, size: int = 1024, min_len: int = 5) -> np.ndarray:
    """将 3D 血管轨迹按实测半径栅格化为 (N, size, size) uint16 实例标签体数据 (ID = 1..M)."""
    vol = np.zeros((n_z, size, size), dtype=np.uint16)
    scale = size / 2048.0
    sel = [t for t in tracks if t["length"] >= min_len]
    # 按长度升序绘制, 保证长血管优先不被短血管覆盖
    sel.sort(key=lambda t: t["length"])
    for lbl_id, tr in enumerate(sel, 1):
        lbl = min(lbl_id, 65535)
        for pt in tr["pts"]:
            z, _sec, cx, cy, r_eq, _c = pt
            if 0 <= z < n_z:
                ix = int(round(map_coord_2048(cx, size)))
                iy = int(round(map_coord_2048(cy, size)))
                ir = max(1, int(round(r_eq * scale)))
                cv2.circle(vol[z], (ix, iy), ir, int(lbl), -1)
    return vol


def write_vtk_centerlines(tracks, out_vtk: Path, size: int = 1024, min_len: int = 5, z_scale: float = 1.0):
    """写出标准 VTK Legacy ASCII PolyData 3D 血管中心线 (LPS 坐标系, 与 SimpleITK NIfTI 精确重合)."""
    sel = [t for t in tracks if t["length"] >= min_len]
    scale = size / 2048.0

    points = []
    lines = []
    pt_radius = []
    pt_tlen = []
    pt_tid = []
    pt_jit = []

    p_idx = 0
    for new_id, tr in enumerate(sel, 1):
        pts = tr["pts"]
        if len(pts) < 2:
            continue
        tlen = int(tr["length"])
        jit = float(tr["sigma_lat"]) if np.isfinite(tr["sigma_lat"]) else 0.0
        line_ids = []
        for pt in pts:
            z, _sec, cx, cy, r_eq, _c = pt
            x = map_coord_2048(cx, size)
            y = map_coord_2048(cy, size)
            zv = float(z) * z_scale
            points.append((x, y, zv))
            pt_radius.append(float(r_eq * scale))
            pt_tlen.append(tlen)
            pt_tid.append(new_id)
            pt_jit.append(jit)
            line_ids.append(p_idx)
            p_idx += 1
        lines.append(line_ids)

    n_pts = len(points)
    n_lines = len(lines)
    total_line_ints = sum(1 + len(l) for l in lines)

    with open(out_vtk, "w", encoding="ascii") as f:
        f.write("# vtk DataFile Version 4.2\n")
        f.write("3D Vessel Centerlines (SPACE=LPS, voxel coords matching volume_1024_gray.nii.gz)\n")
        f.write("ASCII\n")
        f.write("DATASET POLYDATA\n")
        f.write(f"POINTS {n_pts} float\n")
        for x, y, zv in points:
            f.write(f"{x:.3f} {y:.3f} {zv:.3f}\n")
        f.write(f"LINES {n_lines} {total_line_ints}\n")
        for l in lines:
            f.write(f"{len(l)} " + " ".join(str(i) for i in l) + "\n")
        f.write(f"POINT_DATA {n_pts}\n")
        f.write("SCALARS radius float 1\nLOOKUP_TABLE default\n")
        for r in pt_radius:
            f.write(f"{r:.3f}\n")
        f.write("SCALARS track_length int 1\nLOOKUP_TABLE default\n")
        for tl in pt_tlen:
            f.write(f"{tl}\n")
        f.write("SCALARS track_id int 1\nLOOKUP_TABLE default\n")
        for tid in pt_tid:
            f.write(f"{tid}\n")
        f.write("SCALARS sigma_lat float 1\nLOOKUP_TABLE default\n")
        for jt in pt_jit:
            f.write(f"{jt:.3f}\n")
    return n_lines, n_pts


def write_obj_tubes(tracks, out_obj: Path, size: int = 1024, min_len: int = 5,
                    z_scale: float = 1.0, n_sides: int = 8):
    """沿每条 3D 血管中心线按实测半径扫掠生成标准 Wavefront .obj 三维管状网格."""
    sel = [t for t in tracks if t["length"] >= min_len]
    scale = size / 2048.0
    angles = np.linspace(0, 2.0 * np.pi, n_sides, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    verts = []
    faces = []
    v_offset = 1  # OBJ 顶点索引从 1 开始
    n_tubes = 0

    for tr in sel:
        pts = tr["pts"]
        if len(pts) < 2:
            continue
        coords = np.array([
            [map_coord_2048(p[2], size), map_coord_2048(p[3], size), float(p[0]) * z_scale]
            for p in pts
        ], dtype=np.float64)
        radii = np.array([max(0.8, float(p[4]) * scale) for p in pts], dtype=np.float64)

        K = len(coords)
        # 逐节点构造正交标架 (保持朝向连续避免扭转)
        rings_start = v_offset
        prev_u = None
        for i in range(K):
            if i == 0:
                t_vec = coords[1] - coords[0]
            elif i == K - 1:
                t_vec = coords[-1] - coords[-2]
            else:
                t_vec = coords[i + 1] - coords[i - 1]
            tn = float(np.linalg.norm(t_vec))
            t_vec = (t_vec / tn) if tn > 1e-6 else np.array([0.0, 0.0, 1.0])

            if prev_u is None:
                ref = np.array([1.0, 0.0, 0.0]) if abs(t_vec[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                u_vec = np.cross(t_vec, ref)
            else:
                # 平行移动上一帧法向量, 消除沿管扭绞
                u_vec = prev_u - np.dot(prev_u, t_vec) * t_vec
                if np.linalg.norm(u_vec) < 1e-6:
                    ref = np.array([1.0, 0.0, 0.0]) if abs(t_vec[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                    u_vec = np.cross(t_vec, ref)
            u_vec = u_vec / max(float(np.linalg.norm(u_vec)), 1e-8)
            v_vec = np.cross(t_vec, u_vec)
            prev_u = u_vec

            c = coords[i]
            r = radii[i]
            for ca, sa in zip(cos_a, sin_a):
                p = c + r * (ca * u_vec + sa * v_vec)
                verts.append(p)
            v_offset += n_sides

        # 连接相邻圆环生成四边形(拆分为 2 个三角形)管壁
        for i in range(K - 1):
            r0 = rings_start + i * n_sides
            r1 = rings_start + (i + 1) * n_sides
            for j in range(n_sides):
                jn = (j + 1) % n_sides
                a0, b0 = r0 + j, r0 + jn
                a1, b1 = r1 + j, r1 + jn
                faces.append((a0, b0, b1))
                faces.append((a0, b1, a1))
        n_tubes += 1

    with open(out_obj, "w", encoding="ascii") as f:
        f.write(f"# 3D Reconstructed Vessel Tubes (n_tubes={n_tubes}, min_len={min_len}, voxel coords size={size})\n")
        for p in verts:
            f.write(f"v {p[0]:.3f} {p[1]:.3f} {p[2]:.3f}\n")
        for a, b, c in faces:
            f.write(f"f {a} {b} {c}\n")
    return n_tubes, len(verts), len(faces)


def write_tracks_csv(tracks, out_csv: Path, size: int = 1024, min_len: int = 5):
    sel = [t for t in tracks if t["length"] >= min_len]
    sc_s = size / 2048.0
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["track_id", "z", "sec", f"x_{size}", f"y_{size}", "x_4096", "y_4096",
                    f"r_{size}", "r_4096", "track_length", "sigma_lat_2048"])
        for new_id, tr in enumerate(sel, 1):
            tlen = int(tr["length"])
            jit = round(float(tr["sigma_lat"]), 3) if np.isfinite(tr["sigma_lat"]) else ""
            for pt in tr["pts"]:
                z, sec, cx, cy, r_eq, _c = pt
                w.writerow([
                    new_id, z, sec,
                    round(map_coord_2048(cx, size), 2), round(map_coord_2048(cy, size), 2),
                    round(map_coord_2048(cx, 4096), 2), round(map_coord_2048(cy, 4096), 2),
                    round(r_eq * sc_s, 2), round(r_eq * 2.0, 2),
                    tlen, jit,
                ])


def write_nifti_sitk(arr_zyx: np.ndarray, out_path: Path, z_scale: float = 1.0):
    img = sitk.GetImageFromArray(arr_zyx)
    img.SetOrigin((0.0, 0.0, 0.0))
    img.SetSpacing((1.0, 1.0, float(z_scale)))
    sitk.WriteImage(img, str(out_path), useCompression=True)


def write_readme(out_dir: Path, dataset: str, n_z: int, size: int, rgb_dir: Path,
                 n_tracks: int, max_len: int, summary_info: dict):
    txt = f"""# {dataset} — 3D 对齐病理切片体数据与 3D 血管骨架交付包 (hr_vsal)

## 目录文件说明
1. `volume_{size}_rgb.tif`
   - 多页 3D 全彩 H&E RGB TIFF 堆栈, 尺寸 (Z={n_z}, Y={size}, X={size}, C=3) uint8 (Deflate 无损压缩).
   - 打开方式: Fiji/ImageJ 直接拖入; Napari 直接 `napari volume_{size}_rgb.tif`.
2. `volume_{size}_gray.nii.gz`
   - 3D 灰度 NIfTI-1 医学体数据, 尺寸 ({size}×{size}×{n_z}) uint8, Origin=(0,0,0), Spacing=(1,1,1).
   - 打开方式: 3D Slicer / ITK-SNAP / Napari 直接拖入.
3. `vessels_label_{size}.nii.gz`
   - 3D 追踪血管实例体素分割标签 NIfTI-1 (uint16, 共 {n_tracks} 条连续 3D 血管, L>=5 层, 最长 {max_len} 层).
   - 打开方式: 在 3D Slicer 中以 Segmentation/LabelMap 导入, 自动与 `volume_{size}_gray.nii.gz` 逐体素精确重合, 一键点击 Show 3D 即可渲染彩色 3D 血管树.
4. `vessels_centerlines.vtk`
   - VTK Legacy PolyData 3D 血管中心线 (SPACE=LPS, 与 SimpleITK NIfTI 坐标完全一致), 附带逐点属性 `radius`, `track_length`, `track_id`, `sigma_lat`.
   - 打开方式: 3D Slicer / ParaView 拖入 (ParaView 中加 Tube 滤镜按 radius 缩放半径、按 track_length 着色).
5. `vessels_tubes.obj`
   - 按实测半径扫掠生成的 3D 立体血管管壁表面网格 (.obj).
   - 打开方式: Windows 3D 查看器 / Blender / MeshLab / 3D Slicer 直接打开旋转查看.
6. `vessels_tracks.csv`
   - 全部 3D 血管逐层中心坐标与管径表格 (同时提供 {size}² 与 4096² 像素坐标).
7. 原生 4096×4096 全彩 PNG 序列目录: `{rgb_dir}`
   - Fiji 中可通过 `File → Import → Image Sequence` 按需导入任意层段或原分辨率 ROI.

## 坐标系约定
- 所有体数据与 3D 几何网格共享同一体素坐标系: X ∈ [0, {size-1}], Y ∈ [0, {size-1}], Z ∈ [0, {n_z-1}], Spacing = (1, 1, 1).
- 如需按真实切片厚度调整 Z 轴拉伸比例, 在 3D Slicer (Volumes → Volume Information → Image Spacing) 或 Fiji (Image → Properties) 中修改 Z spacing 即可.

## 配准与 3D 血管连续性摘要 (hr_vsal)
{json.dumps(summary_info, indent=2, ensure_ascii=False)}
"""
    (out_dir / "README_3D.txt").write_text(txt, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--rgb-dir", required=True)
    ap.add_argument("--tracks", required=True, help="tracks_hr_vsal.json 路径")
    ap.add_argument("--summary", default=None, help="可选 summary.json 路径")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--min-len", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    t0 = time.time()
    rgb_dir = Path(a.rgb_dir)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tr_data = json.loads(Path(a.tracks).read_text(encoding="utf-8"))
    secs = tr_data["secs"]
    tracks = tr_data["tracks"]
    n_z = len(secs)
    summary_info = {}
    if a.summary and Path(a.summary).exists():
        st = json.loads(Path(a.summary).read_text(encoding="utf-8"))
        summary_info = st.get("stages", {}).get("hr_vsal", {})

    print(f"=== 生成 3D 交付包: {a.dataset} ({n_z} 层, {a.size}², 轨迹 {len(tracks)} 条) ===", flush=True)

    # 1) 加载并降采样全彩 RGB 3D 体数据
    vol_rgb = load_rgb_stack_resized(rgb_dir, secs, size=a.size, workers=a.workers)
    tif_path = out / f"volume_{a.size}_rgb.tif"
    tifffile.imwrite(
        str(tif_path), vol_rgb,
        photometric="rgb", compression="deflate", bigtiff=True,
        metadata={"axes": "ZYXC"},
    )
    print(f"  [1/6] {tif_path.name}: {vol_rgb.shape} ({tif_path.stat().st_size/1024/1024:.1f} MB, {time.time()-t0:.1f}s)", flush=True)

    # 2) 3D 灰度 NIfTI-1
    vol_gray = np.stack([cv2.cvtColor(vol_rgb[k], cv2.COLOR_RGB2GRAY) for k in range(n_z)], axis=0)
    nii_gray = out / f"volume_{a.size}_gray.nii.gz"
    write_nifti_sitk(vol_gray, nii_gray)
    print(f"  [2/6] {nii_gray.name}: {vol_gray.shape} ({nii_gray.stat().st_size/1024/1024:.1f} MB)", flush=True)

    # 3) 3D 血管实例标签 NIfTI-1
    vol_lbl = build_vessel_label_volume(tracks, n_z, size=a.size, min_len=a.min_len)
    nii_lbl = out / f"vessels_label_{a.size}.nii.gz"
    write_nifti_sitk(vol_lbl, nii_lbl)
    print(f"  [3/6] {nii_lbl.name}: unique_vessels={int(vol_lbl.max())} ({nii_lbl.stat().st_size/1024/1024:.2f} MB)", flush=True)

    # 4) VTK PolyData 3D 中心线
    vtk_path = out / "vessels_centerlines.vtk"
    n_lines, n_pts = write_vtk_centerlines(tracks, vtk_path, size=a.size, min_len=a.min_len)
    print(f"  [4/6] {vtk_path.name}: {n_lines} 条血管 / {n_pts} 节点 ({vtk_path.stat().st_size/1024:.1f} KB)", flush=True)

    # 5) Wavefront OBJ 3D 血管管壁网格
    obj_path = out / "vessels_tubes.obj"
    n_tubes, n_v, n_f = write_obj_tubes(tracks, obj_path, size=a.size, min_len=a.min_len)
    print(f"  [5/6] {obj_path.name}: {n_tubes} 根圆管 / {n_v} 顶点 / {n_f} 三角面 ({obj_path.stat().st_size/1024/1024:.2f} MB)", flush=True)

    # 6) CSV 表格 + README
    csv_path = out / "vessels_tracks.csv"
    write_tracks_csv(tracks, csv_path, size=a.size, min_len=a.min_len)
    max_len = max([int(t["length"]) for t in tracks] + [0])
    write_readme(out, a.dataset, n_z, a.size, rgb_dir.resolve(), n_lines, max_len, summary_info)
    print(f"  [6/6] {csv_path.name} + README_3D.txt 完成 (总耗时 {time.time()-t0:.1f}s) → {out}", flush=True)

    # 轻量自检: 回读 TIFF + NIfTI 尺寸和坐标一致性校验
    with tifffile.TiffFile(str(tif_path)) as tf:
        assert tf.series[0].shape == (n_z, a.size, a.size, 3), f"TIFF shape 异常: {tf.series[0].shape}"
    g_chk = sitk.ReadImage(str(nii_gray))
    l_chk = sitk.ReadImage(str(nii_lbl))
    assert g_chk.GetSize() == (a.size, a.size, n_z) and l_chk.GetSize() == (a.size, a.size, n_z)
    assert g_chk.GetSpacing() == l_chk.GetSpacing() and g_chk.GetOrigin() == l_chk.GetOrigin()
    print(f"  [自检通过] TIFF/NIfTI 尺寸与空间元数据 100% 一致.", flush=True)


if __name__ == "__main__":
    main()
