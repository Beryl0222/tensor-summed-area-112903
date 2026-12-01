"""用独立暴力循环核对积分张量统计的正确性。"""

import json
import unittest
from pathlib import Path

import numpy as np

from ticket import TicketWorkspace

BUNDLE_PATH = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"


def brute_force(ws: TicketWorkspace, version_id: str, window_id: str):
    """逐像素、逐格、逐通道的加权统计参考实现。"""
    bundle = ws.bundle
    window = next(w for w in bundle["windows"] if w["id"] == window_id)
    h, w, c = bundle["shape"]
    r0 = max(window["box"][0], 0)
    c0 = max(window["box"][1], 0)
    r1 = min(window["box"][2], h)
    c1 = min(window["box"][3], w)

    weight = np.zeros(c)
    first = np.zeros(c)
    second = np.zeros(c)
    delivered = ws.delivered_strips
    for r in range(r0, r1):
        strip = next(s for s in bundle["strips"] if s["rows"][0] <= r < s["rows"][1])
        if strip["id"] not in delivered:
            continue
        values, weights = ws._regenerate_strip(strip)
        local = r - strip["rows"][0]
        for col in range(c0, c1):
            cell = next(x for x in bundle["calibration"]
                        if x["box"][0] <= r < x["box"][2]
                        and x["box"][1] <= col < x["box"][3])
            gain, bias = ws._calibration[version_id][cell["id"]]
            ww = weights[local, col]
            corrected = gain * values[local, col] + bias
            weight += ww
            first += ww * corrected
            second += ww * corrected * corrected
    safe = np.where(weight > 0, weight, 1.0)
    mean = first / safe
    variance = second / safe - mean * mean
    return weight, mean, variance


class NumericsParityTests(unittest.TestCase):
    def setUp(self):
        self.ws = TicketWorkspace(BUNDLE_PATH)
        self.ws.deliver_available("v0")
        self.ws.advance_phase("correction")
        self.ws.deliver_available("v1")

    def test_each_window_matches_brute_force(self):
        for version_id in ("v0", "v1", "v2"):
            for window in self.ws.bundle["windows"]:
                with self.subTest(version=version_id, window=window["id"]):
                    stats = self.ws.window_statistics(version_id, window["id"])
                    bw, bmean, bvar = brute_force(
                        self.ws, version_id, window["id"])
                    np.testing.assert_allclose(stats["weight"], bw, rtol=1e-12, atol=1e-12)
                    np.testing.assert_allclose(stats["mean"], bmean, rtol=1e-12)
                    # 两种独立累加顺序的方差只差舍入噪声，容差取工作区自己
                    # 给出的保守误差带（同量级），并对小方差给绝对下限。
                    tol = float(np.max(stats["variance_error_bound"]))
                    np.testing.assert_allclose(
                        stats["variance"], bvar, rtol=1e-12, atol=max(tol, 1e-7))

    def test_missing_strip_only_affects_covering_windows(self):
        # v0 只交付 north/end，mid 缺失；覆盖 mid 行的 border/dark-edge 为零权。
        fresh = TicketWorkspace(BUNDLE_PATH)
        fresh.deliver_available("v0")
        border = fresh.window_statistics("v0", "border")
        dark = fresh.window_statistics("v0", "dark-edge")
        head = fresh.window_statistics("v0", "head")  # 完全落在 north
        np.testing.assert_array_equal(border["weight"], np.zeros(2))
        np.testing.assert_array_equal(dark["weight"], np.zeros(2))
        self.assertGreater(head["weight"].sum(), 0.0)
        # 补交 mid 后，同一窗口权重由零变正，而 head 不受影响。
        fresh.advance_phase("correction")
        fresh.deliver_strip("mid")
        border_after = fresh.window_statistics("v1", "border")
        head_after = fresh.window_statistics("v1", "head")
        self.assertGreater(border_after["weight"].sum(), 0.0)
        np.testing.assert_allclose(head["weight"], head_after["weight"])

    def test_image_intersection_clip(self):
        # badge 列框 [−1, 5)，与图面相交后列从 0 开始。
        stats = self.ws.window_statistics("v1", "badge")
        self.assertEqual(stats["image_box"], [1, 0, 5, 5])
        self.assertFalse(stats["empty_intersection"])

    def test_center_pixel_standardization(self):
        stats = self.ws.window_statistics("v1", "dark-edge")
        self.assertTrue(stats["centre_valid"])
        self.assertEqual(stats["centre_cell"], "C0")
        # 中心 (2,2) 属 mid 条带、C0 格，独立计算校正后中心值。
        strip = next(s for s in self.ws.bundle["strips"] if s["id"] == "mid")
        values, _ = self.ws._regenerate_strip(strip)
        gain, bias = self.ws._calibration["v1"]["C0"]
        expected = gain * values[0, 2] + bias
        np.testing.assert_allclose(stats["centre_value"], expected)


if __name__ == "__main__":
    unittest.main()
