"""分类资格、未确认判定、请求归档回查与交换包校验测试。"""

import unittest
from pathlib import Path

import numpy as np

from ticket import (
    ABOVE_FLOOR,
    BELOW_FLOOR,
    BundleError,
    NO_POSITIVE_WEIGHT,
    TicketWorkspace,
    VARIANCE_NOT_EVALUATED,
    VARIANCE_UNCONFIRMED,
    WEIGHT_INSUFFICIENT,
    WEIGHT_OK,
)

BUNDLE_PATH = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"


def make_workspace():
    ws = TicketWorkspace(BUNDLE_PATH)
    ws.deliver_available("v0")
    ws.advance_phase("correction")
    ws.deliver_available("v1")
    return ws


class ClassificationTests(unittest.TestCase):
    def setUp(self):
        self.ws = make_workspace()

    def test_weight_and_variance_gates_are_distinct(self):
        # head：正权总量低于 min_weight，方差门根本不评估，与方差过小可区分。
        result = self.ws.classify("v1", "head")
        self.assertFalse(result["consumable"])
        self.assertEqual(result["reason"], "centre_invalid")
        for channel in result["channel_status"]:
            self.assertEqual(channel["weight"], WEIGHT_INSUFFICIENT)
            self.assertEqual(channel["variance"], VARIANCE_NOT_EVALUATED)

    def test_no_positive_weight_separately_identified(self):
        fresh = TicketWorkspace(BUNDLE_PATH)
        fresh.deliver_available("v0")  # mid 缺失，border 完全无正权
        result = fresh.classify("v0", "border")
        for channel in result["channel_status"]:
            self.assertEqual(channel["weight"], NO_POSITIVE_WEIGHT)
            self.assertEqual(channel["variance"], VARIANCE_NOT_EVALUATED)

    def test_unconfirmed_when_evidence_cannot_locate_floor(self):
        # head 真实方差为 0；若调用方把权重门槛降到实际权重以下，方差门
        # 面对 1e-10 的阈值与同量级数值误差带，必须标为未确认而非 below。
        stats = self.ws.window_statistics("v1", "head")
        # 直接以数值证据复核：gap 落在误差带内即未确认。
        for ch in range(self.ws.channels):
            gap = abs(stats["variance"][ch] - stats["variance_floor"])
            self.assertLessEqual(gap, stats["variance_error_bound"][ch])
        # 用一个放宽权重门槛的临时窗口验证完整裁决路径。
        bundle = self.ws.bundle
        relaxed = dict(bundle)
        relaxed["windows"] = [
            dict(w, min_weight=1) if w["id"] == "head" else dict(w)
            for w in bundle["windows"]
        ]
        relaxed_ws = TicketWorkspace(relaxed)
        relaxed_ws.deliver_available("v0")
        relaxed_ws.advance_phase("correction")
        relaxed_ws.deliver_available("v1")
        result = relaxed_ws.classify("v1", "head")
        # 中心 (0,2) 通道0 权重为 0，仍因中心无效不可消费；但通道1 权重
        # 达标，其方差门必须给出 unconfirmed。
        self.assertFalse(result["consumable"])
        self.assertEqual(result["channel_status"][1]["weight"], WEIGHT_OK)
        self.assertEqual(result["channel_status"][1]["variance"],
                         VARIANCE_UNCONFIRMED)

    def test_consumable_window_requires_all_channels_above_floor(self):
        result = self.ws.classify("v2", "badge")
        self.assertTrue(result["consumable"])
        self.assertEqual(result["reason"], "consumable")
        for channel in result["channel_status"]:
            self.assertEqual(channel["weight"], WEIGHT_OK)
            self.assertEqual(channel["variance"], ABOVE_FLOOR)

    def test_dark_edge_below_floor_is_distinct_from_unconfirmed(self):
        result = self.ws.classify("v1", "dark-edge")
        self.assertFalse(result["consumable"])
        self.assertEqual(result["reason"], "below_floor")
        for channel in result["channel_status"]:
            self.assertEqual(channel["variance"], BELOW_FLOOR)


class RequestAndReviewTests(unittest.TestCase):
    def test_requests_archive_original_version_and_review_offline(self):
        ws = make_workspace()
        first = ws.issue_request("exposure-check")
        self.assertEqual(ws.phase, "query")
        self.assertEqual(first["version"], "v1")
        self.assertEqual(first["available_strips"],
                         ["end", "mid", "north"])
        windows = [r["window"] for r in first["results"]]
        self.assertEqual(windows, ["head", "dark-edge"])

        review = ws.review_request("exposure-check")
        self.assertEqual(review["version"], "v1")
        self.assertEqual(review["delivered_strips"],
                         ["end", "mid", "north"])
        self.assertTrue(review["calibration_still_current"])
        # 回查返回的是当时的校正事实（v1 的 C0 偏置 0.25），不是 v2 的 0.5。
        np.testing.assert_allclose(review["calibration"]["C0"][1],
                                   [0.25, -32.0])
        # 回查结果与当时发放内容逐字段一致。
        self.assertEqual(
            [r["reason"] for r in review["results"]],
            [r["reason"] for r in first["results"]])

    def test_second_request_uses_corrected_version(self):
        ws = make_workspace()
        ws.issue_request("exposure-check")
        second = ws.issue_request("current-check")
        self.assertEqual(second["version"], "v2")
        self.assertEqual([r["window"] for r in second["results"]],
                         ["head", "dark-edge", "badge"])
        # 两个请求共享的 dark-edge 在新版本给出不同资格证据。
        dark = next(r for r in second["results"] if r["window"] == "dark-edge")
        self.assertEqual(dark["channel_status"][0]["variance"], ABOVE_FLOOR)
        # 回查第一份请求仍保留 v1 的旧结论，不被后续版本覆盖。
        old = ws.review_request("exposure-check")
        old_dark = next(r for r in old["results"] if r["window"] == "dark-edge")
        self.assertEqual(old_dark["channel_status"][0]["variance"],
                         BELOW_FLOOR)
        self.assertTrue(old["calibration_still_current"])

    def test_review_unknown_request_raises(self):
        ws = make_workspace()
        with self.assertRaises(KeyError):
            ws.review_request("does-not-exist")


class BundleValidationTests(unittest.TestCase):
    def _base(self):
        import json
        return json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))

    def test_overlapping_calibration_rejected(self):
        bundle = self._base()
        bundle["calibration"][1]["box"] = [2, 0, 5, 6]  # 与 C0 重叠
        with self.assertRaises(BundleError):
            TicketWorkspace(bundle)

    def test_incomplete_strip_coverage_rejected(self):
        bundle = self._base()
        bundle["strips"][-1]["rows"] = [4, 4]  # 空条带
        with self.assertRaises(BundleError):
            TicketWorkspace(bundle)

    def test_unknown_strip_in_version_rejected(self):
        bundle = self._base()
        bundle["versions"][0]["available"] = ["north", "ghost"]
        with self.assertRaises(BundleError):
            TicketWorkspace(bundle)

    def test_bad_read_budget_rejected(self):
        bundle = self._base()
        bundle["limits"]["source_reads"] = [3, 1]  # 必须三段
        with self.assertRaises(BundleError):
            TicketWorkspace(bundle)

    def test_centre_out_of_bounds_rejected(self):
        bundle = self._base()
        bundle["windows"][0]["centre"] = [99, 2]
        with self.assertRaises(BundleError):
            TicketWorkspace(bundle)


if __name__ == "__main__":
    unittest.main()
