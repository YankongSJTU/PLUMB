# -*- coding: utf-8 -*-
"""中文路径安全的 OpenCV 读写 (Windows 下 cv2.imread/imwrite 不支持非 ASCII 路径)."""
from pathlib import Path

import numpy as np
import cv2


def imread(path, flags=cv2.IMREAD_COLOR):
    """文件不存在/为空 → None (与 cv2.imread 行为一致, 调用方按缺失处理)."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except (FileNotFoundError, OSError):
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite(path, img, ext=".png", params=()):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(ext, img, list(params))
    if not ok:
        raise IOError(f"encode failed: {path}")
    with open(str(path), "wb") as f:
        f.write(buf.tobytes())
    return True
