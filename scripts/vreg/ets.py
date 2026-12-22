# -*- coding: utf-8 -*-
"""
Olympus .ets tile reader（基于之前 F:\\mouse-brain-slides\\read_ets.py 验证过的解析）.
entry 格式 (36 字节):
  [0 ] int32  series
  [4 ] int32  tile_col (x)
  [8 ] int32  tile_row (y)
  [12] int32  0
  [16] int32  pyramid_level (0=最细)
  [20] int64  file_offset
  [28] int32  tile_size_bytes
  [32] int32  extra
tile 像素 512x512, JPEG 压缩.
"""
import struct
import io
from pathlib import Path

import numpy as np
from PIL import Image

TILE_PX = 512


def _parse_index(data):
    idx_off = struct.unpack_from('<Q', data, 0x20)[0]
    idx_cnt = struct.unpack_from('<Q', data, 0x28)[0]
    tiles = []
    for i in range(idx_cnt):
        base = idx_off + i * 36
        entry = data[base:base + 36]
        _, col, row, _, level = struct.unpack_from('<iiiii', entry, 0)
        off = struct.unpack_from('<Q', entry, 20)[0]
        sz = struct.unpack_from('<I', entry, 28)[0]
        if sz > 0 and 0 < off < len(data):
            tiles.append((col, row, level, off, sz))
    return tiles


def _pick_level(tiles, max_side):
    """选最细但组合尺寸 <= max_side 的金字塔层; 全超则用最粗层."""
    levels = sorted(set(t[2] for t in tiles))
    for lv in levels:
        lt = [(t[0], t[1]) for t in tiles if t[2] == lv]
        side = max((max(t[0] for t in lt) + 1) * TILE_PX,
                   (max(t[1] for t in lt) + 1) * TILE_PX)
        if side <= max_side:
            return lv
    return levels[-1]


def _assemble(data, tiles, level):
    lvl = [(c, r, o, s) for c, r, lv, o, s in tiles if lv == level]
    if not lvl:
        return None
    W = (max(t[0] for t in lvl) + 1) * TILE_PX
    H = (max(t[1] for t in lvl) + 1) * TILE_PX
    canvas = Image.new('RGB', (W, H), (255, 255, 255))
    for c, r, o, s in lvl:
        raw = data[o:o + s]
        try:
            canvas.paste(Image.open(io.BytesIO(raw)).convert('RGB'),
                         (c * TILE_PX, r * TILE_PX))
        except Exception:
            pass
    return canvas


def read_ets(ets_path, max_side=5120):
    """读取一个 .ets, 返回 PIL RGB (最长边<=max_side 的金字塔层, 必要时再缩)."""
    ets_path = Path(ets_path)
    with open(str(ets_path), 'rb') as f:
        data = f.read()
    tiles = _parse_index(data)
    if not tiles:
        return None
    lv = _pick_level(tiles, max_side)
    img = _assemble(data, tiles, lv)
    if img is None:
        return None
    w, h = img.size
    if max(w, h) > max_side:
        s = max_side / max(w, h)
        img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
    return img


def collect_stacks(base_dir, slide_range=(1, 200)):
    """返回 [(slide_num, stack_idx, stack_path), ...] 按层序排列; 排除 stack1 (全景)."""
    base_dir = Path(base_dir)
    items = []
    for n in range(slide_range[0], slide_range[1] + 1):
        folder = base_dir / f"_图像_{n}_"
        if not folder.exists():
            folder = base_dir / f"图像_{n}_"
        if not folder.exists():
            continue
        stacks = sorted(
            [p for p in folder.iterdir()
             if p.is_dir() and p.name.startswith('stack') and p.name != 'stack1'],
            key=lambda p: int(p.name.replace('stack', '')))
        for si, sp in enumerate(stacks):
            items.append((n, si, sp))
    return items
