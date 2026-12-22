"""合成最小用例验证 run_sota_bench.valis_rigid_report / valis_rescue_rigid_outliers 的约定 (processed 尺度 400x300).
在集群登录节点跑: env_sota/bin/python -I tests/test_valis_rescue.py"""
import sys, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import run_sota_bench as R
from valis import warp_tools
W, H = 400, 300   # processed shape (w, h)


class S:
    def __init__(self, name, M):
        self.name, self.M = name, np.asarray(M, float)
        self.processed_img_shape_rc = np.array([H, W])
        self.reg_img_shape_rc = None
        self.aligned_slide_shape_rc = None


def fwd_to_inv(T):  # 给正向 (源->对齐) 矩阵, 返回 VALIS 存的逆向
    return np.linalg.inv(T)


class Fake:
    def __init__(self, slides):
        self.slide_dict = {s.name: s for s in slides}
        self.aligned_img_shape_rc = None
        self.aligned_slide_shape_rc = None
        self.masks_built = 0

    def get_ref_slide(self):
        return self.slide_dict["ref"]

    def get_slide(self, n):
        return self.slide_dict[n]

    def get_aligned_slide_shape(self, lvl):  # 简化: 全分辨率 = processed x 4
        return np.array(self.aligned_img_shape_rc) * 4

    def create_crop_masks(self):
        self.masks_built += 1


def T(tx, ty, s=1.0):
    return np.array([[s, 0, tx], [0, s, ty], [0, 0, 1.0]])


slides = [
    S("ref", np.eye(3)),                                   # 参考: 恒等
    S("shift", fwd_to_inv(T(120, 40))),                    # 正向平移 (+120,+40): 大部分重叠 (0.56), 不该被重置
    S("negshift", fwd_to_inv(T(-200, 0))),                 # 负坐标: 触发 pad
    S("boom", fwd_to_inv(T(0, 0, 50.0))),                  # 尺度 50x: 甩飞, 该被重置
    S("far", fwd_to_inv(T(20000, 5000))),                  # 平移 2 万 px: 甩飞
]
# 按 VALIS 的方式算初始画布 (先 pad 到非负)
reg = Fake(slides)
minx = miny = np.inf
maxx = maxy = -np.inf
for s in slides:
    c = warp_tools.get_corners_of_image(s.processed_img_shape_rc)[:, ::-1].astype(float)
    wc = warp_tools.warp_xy(c, M=s.M)
    minx = min(minx, wc[:, 0].min()); maxx = max(maxx, wc[:, 0].max())
    miny = min(miny, wc[:, 1].min()); maxy = max(maxy, wc[:, 1].max())
pad = np.eye(3); pad[0, 2] = minx; pad[1, 2] = miny
for s in slides:
    s.M = s.M @ pad
shape = np.array([int(np.ceil(maxy - miny)), int(np.ceil(maxx - minx))])
reg.aligned_img_shape_rc = shape
reg.aligned_slide_shape_rc = shape * 4
print("initial canvas", shape, "(expect [15000 20600])")
summ, rows = R.valis_rigid_report(reg, "synthetic-before")
by = {r["name"]: r for r in rows}
print("shift overlap", round(by["shift"]["overlap"], 3), "(expect (260*260)/(300*400) =", round(260 * 260 / (300 * 400), 3), ")")
print("negshift overlap", round(by["negshift"]["overlap"], 3), "(expect (200*300)/(300*400) = 0.5)")
print("ref bbox", [round(by["ref"][k]) for k in ("x0", "y0", "x1", "y1")], "(expect [200, 0, 600, 300])")
res = R.valis_rescue_rigid_outliers(reg)
print("rescued:", res["n_rescued"], [r["name"] for r in res["rescued"]], "(expect 2: boom, far)")
summ2, rows2 = R.valis_rigid_report(reg, "synthetic-after")
by2 = {r["name"]: r for r in rows2}


def cx(r):
    return (r["x0"] + r["x1"]) / 2


def cy(r):
    return (r["y0"] + r["y1"]) / 2


print("after: ref bbox", [round(by2["ref"][k]) for k in ("x0", "y0", "x1", "y1")], "(expect [200, 0, 600, 300])")
print("after: shift center - ref center", round(cx(by2["shift"]) - cx(by2["ref"])), round(cy(by2["shift"]) - cy(by2["ref"])), "(expect 120 40)")
print("after: negshift center - ref center", round(cx(by2["negshift"]) - cx(by2["ref"])), round(cy(by2["negshift"]) - cy(by2["ref"])), "(expect -200 0)")
print("after: boom scale", round(by2["boom"]["scale"], 3), "center - ref center", round(cx(by2["boom"]) - cx(by2["ref"])), round(cy(by2["boom"]) - cy(by2["ref"])), "(expect 1.0 0 0)")
print("after: canvas", summ2["aligned_img_shape_rc"], "(expect [340, 720]: x -200..520 = negshift..shift, y 0..340 = shift(+40)+300)")
print("min corner >= 0:", all(min(r["x0"], r["y0"]) >= -1e-6 for r in rows2), "| crop masks rebuilt:", reg.masks_built, "(expect 1)")
assert res["n_rescued"] == 2 and {r["name"] for r in res["rescued"]} == {"boom", "far"}
assert abs(by2["shift"]["x0"] - by2["ref"]["x0"] - 120) < 1e-6 and abs(by2["shift"]["y0"] - by2["ref"]["y0"] - 40) < 1e-6
assert abs(cx(by2["boom"]) - cx(by2["ref"])) < 1e-6 and abs(by2["boom"]["scale"] - 1) < 1e-9
assert list(summ2["aligned_img_shape_rc"]) == [340, 720], summ2["aligned_img_shape_rc"]

# _valis_instrument_mask_creation 的包装必须调用原函数 (2026-12-17 曾写成调用自己 → 无限递归)
from valis import registration as valis_reg
_orig_warp = valis_reg.Slide.warp_img
try:
    valis_reg.Slide.warp_img = lambda self, *a, **k: ("orig", self.name)
    R._valis_instrument_mask_creation()
    R._valis_instrument_mask_creation()  # 二次调用不得再包一层
    out = valis_reg.Slide.warp_img(S("probe", np.eye(3)))
    assert out == ("orig", "probe"), out
    assert getattr(valis_reg.Slide.warp_img, "_vreg_timed", False)
    print("instrumentation wrapper OK:", out)
finally:
    valis_reg.Slide.warp_img = _orig_warp
print("ALL ASSERTS PASSED")
