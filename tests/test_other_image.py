"""同一入口服务另一幅图与另一种标定分割的可移植性测试。

这里的合成包由测试代码直接构造（不是外部下载文件），几何结构、条带切分
与标定分割都与 inputs/exchange.json 不同，用于证明 TicketWorkspace 不绑定
特定图面或分割方式。
"""

import unittest

import numpy as np

from ticket import (
    ABOVE_FLOOR,
    TicketWorkspace,
    WEIGHT_OK,
)


def build_other_bundle():
    """4 行 5 列 2 通道；条带按行切两半，标定按列切两半（与样例方向不同）。"""
    return {
        "shape": [4, 5, 2],
        "strips": [
            {"id": "top", "rows": [0, 2], "baseline": 8000, "seed": 77},
            {"id": "bottom", "rows": [2, 4], "baseline": 9000, "seed": 88},
        ],
        # 纵向分割：左两列一格、右三列一格，无重叠且覆盖全图。
        "calibration": [
            {"id": "L", "box": [0, 0, 4, 2], "gain": [1, 1], "bias": [0, 0]},
            {"id": "R", "box": [0, 2, 4, 5], "gain": [2, 1], "bias": [5, -1]},
        ],
        "versions": [
            {"id": "a", "available": ["top", "bottom"]},
        ],
        "windows": [
            # 横跨左右两个标定格，中心落在右格。
            {"id": "span", "box": [0, 0, 4, 5], "centre": [0, 3],
             "min_weight": 4, "variance_floor": 0.0},
            # 完全落在左格内的小窗。
            {"id": "left-only", "box": [0, 0, 2, 2], "centre": [0, 1],
             "min_weight": 1, "variance_floor": 1e9},
        ],
        "limits": {
            "workspace_cells": 512,
            "source_reads": [2, 0, 0],
            "large_shape": [4003, 727, 6],
        },
        "requests": [
            {"id": "check", "version": "a", "windows": ["span", "left-only"]},
        ],
    }


class PortabilityTests(unittest.TestCase):
    def test_same_entry_serves_other_image_and_split(self):
        bundle = build_other_bundle()
        ws = TicketWorkspace(bundle)
        ws.deliver_available("a")

        # 存储口径随新图尺寸变化，但仍是一组三张积分表。
        h, w, c = bundle["shape"]
        ws.window_statistics("a", "span")
        self.assertEqual(ws.active_cell_count(), 3 * (h + 1) * (w + 1) * c)
        self.assertTrue(ws.within_workspace_budget())

        # 跨列标定格的窗口逐格统计，两格都被覆盖且各自先仿射再汇总。
        stats = ws.window_statistics("a", "span")
        self.assertEqual({entry["cell"] for entry in stats["cells"]}, {"L", "R"})
        self.assertEqual(stats["centre_cell"], "R")
        self.assertTrue(stats["centre_valid"])

        # 与独立暴力计算核对有效权重、均值、方差与中心标准化值。
        weight = np.zeros(c)
        first = np.zeros(c)
        second = np.zeros(c)
        for strip in bundle["strips"]:
            values, weights = ws._regenerate_strip(
                next(s for s in bundle["strips"] if s["id"] == strip["id"]))
            r0, _ = strip["rows"]
            for r in range(values.shape[0]):
                for col in range(w):
                    cell = "L" if col < 2 else "R"
                    gain = np.array(bundle["calibration"][0 if cell == "L" else 1]["gain"], float)
                    bias = np.array(bundle["calibration"][0 if cell == "L" else 1]["bias"], float)
                    ww = weights[r, col]
                    y = gain * values[r, col] + bias
                    weight += ww
                    first += ww * y
                    second += ww * y * y
        mean = first / weight
        variance = second / weight - mean ** 2
        np.testing.assert_allclose(stats["weight"], weight)
        np.testing.assert_allclose(stats["mean"], mean)
        np.testing.assert_allclose(stats["variance"], variance,
                                   atol=max(float(np.max(stats["variance_error_bound"])), 1e-7))

        # 中心值按右格 (gain=2, bias=5/-1) 标准化。
        top_values, _ = ws._regenerate_strip(bundle["strips"][0])
        expected_centre = np.array([2.0, 1.0]) * top_values[0, 3] + np.array([5.0, -1.0])
        np.testing.assert_allclose(stats["centre_value"], expected_centre)

        # 真正交给分类器的结果可经同一入口复核。
        record = ws.issue_request("check")
        span, left_only = record["results"]
        self.assertTrue(span["consumable"])
        self.assertTrue(all(ch["weight"] == WEIGHT_OK and ch["variance"] == ABOVE_FLOOR
                            for ch in span["channel_status"]))
        self.assertFalse(left_only["consumable"])  # 方差低于 1e9 的高门槛

        review = ws.review_request("check")
        self.assertEqual(review["version"], "a")
        self.assertEqual([r["window"] for r in review["results"]],
                         ["span", "left-only"])


if __name__ == "__main__":
    unittest.main()
