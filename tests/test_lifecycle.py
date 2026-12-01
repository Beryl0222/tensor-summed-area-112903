"""生命周期、读取预算、存储口径与跨格标定行为测试。"""

import unittest
from pathlib import Path

import numpy as np

from ticket import (
    ABOVE_FLOOR,
    BELOW_FLOOR,
    NO_POSITIVE_WEIGHT,
    PHASE_BUILD,
    PHASE_CORRECTION,
    PHASE_QUERY,
    PhaseError,
    ReadBudgetExceeded,
    TicketWorkspace,
    VARIANCE_NOT_EVALUATED,
    VARIANCE_UNCONFIRMED,
    WEIGHT_INSUFFICIENT,
    WEIGHT_OK,
)

BUNDLE_PATH = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"


class LifecycleTests(unittest.TestCase):
    def test_phases_advance_forward_only(self):
        ws = TicketWorkspace(BUNDLE_PATH)
        self.assertEqual(ws.phase, PHASE_BUILD)
        ws.advance_phase(PHASE_CORRECTION)
        self.assertEqual(ws.phase, PHASE_CORRECTION)
        with self.assertRaises(PhaseError):
            ws.advance_phase(PHASE_BUILD)
        ws.advance_phase(PHASE_QUERY)
        self.assertEqual(ws.phase, PHASE_QUERY)

    def test_read_budget_per_phase(self):
        ws = TicketWorkspace(BUNDLE_PATH)
        self.assertEqual(ws.reads_remaining, (3, 1, 0))
        ws.deliver_strip("north")
        ws.deliver_strip("end")
        self.assertEqual(ws.reads_used, (2, 0, 0))
        # 重复交付不计费。
        ws.deliver_strip("north")
        self.assertEqual(ws.reads_used, (2, 0, 0))
        ws.advance_phase(PHASE_CORRECTION)
        ws.deliver_strip("mid")
        self.assertEqual(ws.reads_used, (2, 1, 0))
        # 更正阶段预算只有 1 次：再读未读条带会超预算（本包已无未读条带，
        # 故用一个独立工作区制造第二次更正读取）。
        other = TicketWorkspace(BUNDLE_PATH)
        other.advance_phase(PHASE_CORRECTION)
        other.deliver_strip("north")
        with self.assertRaises(ReadBudgetExceeded):
            other.deliver_strip("mid")

    def test_query_phase_never_reads_source(self):
        ws = TicketWorkspace(BUNDLE_PATH)
        ws.deliver_available("v0")
        ws.advance_phase(PHASE_CORRECTION)
        ws.deliver_available("v1")
        ws.advance_phase(PHASE_QUERY)
        with self.assertRaises(PhaseError):
            ws.deliver_strip("north")
        # 取窗与中心像素再生都不增加任何阶段的读取计数。
        before = ws.reads_used
        ws.window_statistics("v1", "dark-edge")
        ws.window_statistics("v1", "head")
        self.assertEqual(ws.reads_used, before)

    def test_regeneration_after_release_is_free_and_deterministic(self):
        ws = TicketWorkspace(BUNDLE_PATH)
        # 初建交付首批条带（2 次读取），更正阶段补交 mid（1 次）。
        ws.deliver_strip("north")
        ws.deliver_strip("end")
        ws.advance_phase(PHASE_CORRECTION)
        ws.deliver_strip("mid")
        reads_after_delivery = ws.reads_used
        # 重建表与取中心像素反复再生已读条带，均不再计 source read。
        ws._tables_dirty = True
        ws._ensure_tables()
        ws.window_statistics("v1", "dark-edge")
        self.assertEqual(ws.reads_used, reads_after_delivery)


class StorageTests(unittest.TestCase):
    def test_single_set_of_tables_within_workspace_budget(self):
        ws = TicketWorkspace(BUNDLE_PATH)
        ws.deliver_available("v0")
        ws.advance_phase(PHASE_CORRECTION)
        ws.deliver_available("v1")
        ws.window_statistics("v1", "head")  # 触发表物化
        h, w, c = ws.bundle["shape"]
        expected = 3 * (h + 1) * (w + 1) * c
        self.assertEqual(ws.active_cell_count(), expected)
        self.assertEqual(ws.full_resolution_arrays(), 3)
        self.assertTrue(ws.within_workspace_budget())
        self.assertLessEqual(ws.active_cell_count(),
                             ws.bundle["limits"]["workspace_cells"])

    def test_no_full_resolution_image_per_version(self):
        ws = TicketWorkspace(BUNDLE_PATH)
        ws.deliver_available("v1")
        ws.advance_phase(PHASE_QUERY)
        # 三个版本只增加小体量校正事实，不增加任何全分辨率数组。
        for version_id in ("v0", "v1", "v2"):
            ws.window_statistics(version_id, "head")
        self.assertEqual(ws.full_resolution_arrays(), 3)
        lh, lw, lc = ws.bundle["limits"]["large_shape"]
        one_corrected_image = lh * lw * lc
        # 即便只多存一张大尺寸校正全图也会远超工作区预算口径，证明部署
        # 选择是不按版本存校正全图。
        self.assertGreater(one_corrected_image, ws.bundle["limits"]["workspace_cells"])

    def test_calibration_facts_are_small_vectors(self):
        ws = TicketWorkspace(BUNDLE_PATH)
        n_versions = len(ws.bundle["versions"])
        n_cells = len(ws.bundle["calibration"])
        channels = ws.channels
        self.assertEqual(ws.fact_cell_count(),
                         n_versions * n_cells * 2 * channels)
        facts = ws.calibration_facts("v2")
        np.testing.assert_allclose(facts["C0"][1], [0.5, -32.0])


class CrossCellCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.ws = TicketWorkspace(BUNDLE_PATH)
        self.ws.deliver_available("v0")
        self.ws.advance_phase(PHASE_CORRECTION)
        self.ws.deliver_available("v1")

    def test_black_level_correction_leaves_within_cell_variance_unchanged(self):
        # head 整窗位于 C0 内：v1->v2 仅 C0 通道0 偏置 +0.25（公共平移），
        # 均值平移而方差必须逐位不变。
        v1 = self.ws.window_statistics("v1", "head")
        v2 = self.ws.window_statistics("v2", "head")
        np.testing.assert_array_equal(v1["variance"], v2["variance"])
        np.testing.assert_allclose(v2["mean"] - v1["mean"], [0.25, 0.0])
        np.testing.assert_allclose(v2["centre_value"] - v1["centre_value"],
                                   [0.25, 0.0])

    def test_cross_cell_window_can_change_eligibility(self):
        # dark-edge 横跨 C0/C1：同一黑位更正改变跨格相对关系，使通道0
        # 从确认低于阈值翻转为确认高于阈值；通道1 不受影响。
        r1 = self.ws.classify("v1", "dark-edge")
        r2 = self.ws.classify("v2", "dark-edge")
        self.assertEqual(r1["channel_status"][0]["variance"], BELOW_FLOOR)
        self.assertEqual(r2["channel_status"][0]["variance"], ABOVE_FLOOR)
        self.assertEqual(r2["channel_status"][1]["variance"], BELOW_FLOOR)
        # 两次都是确凿判定（gap 远大于数值误差带），不是未确认。
        for result in (r1, r2):
            bound = result["stats"]["variance_error_bound"][0]
            gap = abs(result["stats"]["variance"][0]
                      - result["stats"]["variance_floor"])
            self.assertGreater(gap, bound)

    def test_moment_terms_are_never_mixed_across_cells(self):
        # 逐格矩与汇总矩必须一致；每个相交格各自先完成仿射再相加。
        stats = self.ws.window_statistics("v1", "dark-edge")
        cells = {entry["cell"]: entry for entry in stats["cells"]}
        self.assertEqual(set(cells), {"C0", "C1"})
        weight = sum((entry["weight"] for entry in stats["cells"]),
                     np.zeros(2))
        first = sum((entry["first_moment"] for entry in stats["cells"]),
                    np.zeros(2))
        second = sum((entry["second_moment"] for entry in stats["cells"]),
                     np.zeros(2))
        np.testing.assert_allclose(weight, stats["weight"])
        np.testing.assert_allclose(first,
                                   stats["mean"] * stats["weight"])
        np.testing.assert_allclose(second,
                                   (stats["variance"] + stats["mean"] ** 2)
                                   * stats["weight"])


if __name__ == "__main__":
    unittest.main()
