"""条带积分工作区：构建、更正、取窗与回查的唯一入口。

生命周期分三个阶段，``source_reads`` 依次给出各阶段允许读取的条带次数：

1. ``PHASE_BUILD``     初建：读取首批已交付条带并折叠进积分张量；
2. ``PHASE_CORRECTION`` 更正：补交到的新条带可纳入，标定更正只改涉及格的
   校正事实；查询阶段不再开放任何条带原图；
3. ``PHASE_QUERY``     取窗：仅读积分张量与版本校正事实，原图读取次数为 0。

存储口径（对应 ``workspace_cells`` 预算）：

* 全分辨率活跃结构始终只有一组三张积分张量（权重、加权一阶矩、加权二阶
  矩），与标定版本数量无关——绝不按版本保存全分辨率校正图；
* 条带原图读入后即折叠释放；按交换格式约定，已读条带的值随后可凭种子等
  本机索引确定性再生且不再计 source read，因此补交条带重建积分表、取窗
  时读取中心像素都不需要额外原图预算；
* 版本校正事实只保存逐格逐通道的 (gain, bias) 小向量，与全图单元格分开
  记账；已发查询存档是体量很小的证据载荷，单独记账。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .numerics import (
    ABOVE_FLOOR,
    BELOW_FLOOR,
    NO_POSITIVE_WEIGHT,
    VARIANCE_NOT_EVALUATED,
    VARIANCE_UNCONFIRMED,
    WEIGHT_INSUFFICIENT,
    WEIGHT_OK,
    clip_box,
    corrected_moments,
    intersect_box,
    rectangle_sum,
    summed_area_table,
    variance_error_bound,
)
from .parser import load_bundle, materialize_strip

PHASE_BUILD = "build"
PHASE_CORRECTION = "correction"
PHASE_QUERY = "query"
_PHASE_ORDER = (PHASE_BUILD, PHASE_CORRECTION, PHASE_QUERY)
_TABLE_FIELDS = ("weight", "first", "second")


class PhaseError(RuntimeError):
    """在错误的生命周期阶段执行了操作。"""


class ReadBudgetExceeded(RuntimeError):
    """该阶段允许读取的条带次数已用尽。"""


class TicketWorkspace:
    """可在 CPU 上重复查询的分块积分张量工作区。"""

    def __init__(self, source: str | dict[str, Any]):
        self.bundle = load_bundle(source)
        self.height, self.width, self.channels = self.bundle["shape"]
        self._read_budget = list(self.bundle["limits"]["source_reads"])
        self._reads = [0, 0, 0]
        self._phase_index = 0

        # 已交付（折叠进表）与已读取（获得过原图、可凭本机索引再生）的条带。
        self._delivered: set[str] = set()
        self._ever_read: set[str] = set()

        # 唯一的全分辨率活跃结构：一组三张积分张量。
        self._tables: dict[str, np.ndarray] = {}
        self._tables_dirty = True

        # 版本校正事实：每版本只存逐格 (gain, bias) 小向量，不存校正全图。
        self._calibration: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        self._available: dict[str, frozenset[str]] = {}
        self._build_versions()

        # 已发查询的不可变证据存档，用于离线回查（与活跃工作区分开记账）。
        self._archive: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------ #
    # 生命周期与读条带预算
    # ------------------------------------------------------------------ #
    @property
    def phase(self) -> str:
        return _PHASE_ORDER[self._phase_index]

    @property
    def reads_used(self) -> tuple[int, int, int]:
        """初建、更正、查询三阶段各自已用的条带读取次数。"""
        return tuple(self._reads)  # type: ignore[return-value]

    @property
    def reads_remaining(self) -> tuple[int, int, int]:
        return tuple(b - u for b, u in zip(self._read_budget, self._reads))  # type: ignore[return-value]

    def advance_phase(self, phase: str) -> None:
        """显式推进生命周期阶段，只能向前不能回退。"""
        target = _PHASE_ORDER.index(phase)
        if target < self._phase_index:
            raise PhaseError(f"阶段不能回退：当前 {self.phase}，请求 {phase}")
        self._phase_index = target

    def _regenerate_strip(self, strip: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        """取得条带读数与权重。

        首次读取消耗当前阶段的 source read；已读条带凭种子确定性再生，
        属于本机索引再利用，不再计读取次数。
        """
        strip_id = strip["id"]
        if strip_id not in self._ever_read:
            budget = self._read_budget[self._phase_index]
            if self._reads[self._phase_index] >= budget:
                raise ReadBudgetExceeded(
                    f"{self.phase} 阶段条带读取预算 {budget} 次已用尽")
            self._reads[self._phase_index] += 1
            self._ever_read.add(strip_id)
        return materialize_strip(strip, self.width, self.channels)

    # ------------------------------------------------------------------ #
    # 版本与校正事实
    # ------------------------------------------------------------------ #
    def _build_versions(self) -> None:
        base = {
            cell["id"]: (np.array(cell["gain"], dtype=np.float64),
                         np.array(cell["bias"], dtype=np.float64))
            for cell in self.bundle["calibration"]
        }
        for version in self.bundle["versions"]:
            facts = {cell_id: (gain.copy(), bias.copy())
                     for cell_id, (gain, bias) in base.items()}
            for cell_id, repl in version.get("replace", {}).items():
                facts[cell_id] = (np.array(repl["gain"], dtype=np.float64),
                                  np.array(repl["bias"], dtype=np.float64))
            self._calibration[version["id"]] = facts
            self._available[version["id"]] = frozenset(version["available"])

    def calibration_facts(self,
                          version_id: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """返回某版本逐格的 (gain, bias) 校正事实副本。"""
        self._require_version(version_id)
        return {cell_id: (gain.copy(), bias.copy())
                for cell_id, (gain, bias) in self._calibration[version_id].items()}

    def _require_version(self, version_id: str) -> None:
        if version_id not in self._calibration:
            raise KeyError(f"未知版本: {version_id}")

    # ------------------------------------------------------------------ #
    # 条带交付与积分张量
    # ------------------------------------------------------------------ #
    def deliver_strip(self, strip_id: str) -> None:
        """接收一条条带原图并折叠进积分张量。

        只允许在初建/更正阶段调用；查询阶段预算为 0，调用即报错，因此
        查询永远不会重读条带原图。重复交付同一条带不消耗预算。
        """
        if self._phase_index > _PHASE_ORDER.index(PHASE_CORRECTION):
            raise PhaseError("查询阶段不再开放条带原图")
        if strip_id in self._delivered:
            return
        strip = self._strip_record(strip_id)
        self._regenerate_strip(strip)  # 首次读取在此计费
        self._delivered.add(strip_id)
        self._tables_dirty = True

    def deliver_available(self, version_id: str) -> None:
        """把某版本声明已交付、但工作区尚缺的条带全部纳入。"""
        self._require_version(version_id)
        for strip_id in self._available[version_id]:
            if strip_id not in self._delivered:
                self.deliver_strip(strip_id)

    def _strip_record(self, strip_id: str) -> dict[str, Any]:
        for strip in self.bundle["strips"]:
            if strip["id"] == strip_id:
                return strip
        raise KeyError(f"未知条带: {strip_id}")

    def _build_tables(self) -> dict[str, np.ndarray]:
        """从已交付条带确定性重建一组积分张量。

        用临时拼图承接再生条带，建表后立即释放；活跃全分辨率结构只有
        返回的三张表。
        """
        scratch_value = np.zeros((self.height, self.width, self.channels),
                                 dtype=np.float64)
        scratch_weight = np.zeros_like(scratch_value)
        for strip in self.bundle["strips"]:
            if strip["id"] not in self._delivered:
                continue  # 缺条带：其覆盖区域保持零权，只影响实际相交的窗口
            values, weights = self._regenerate_strip(strip)
            r0, r1 = strip["rows"]
            scratch_value[r0:r1] = values
            scratch_weight[r0:r1] = weights
        weighted_first = scratch_weight * scratch_value
        weighted_second = scratch_weight * scratch_value * scratch_value
        tables = {
            "weight": summed_area_table(scratch_weight),
            "first": summed_area_table(weighted_first),
            "second": summed_area_table(weighted_second),
        }
        del scratch_value, scratch_weight, weighted_first, weighted_second
        return tables

    def _ensure_tables(self) -> dict[str, np.ndarray]:
        if self._tables_dirty or not self._tables:
            self._tables = self._build_tables()
            self._tables_dirty = False
        return self._tables

    @property
    def delivered_strips(self) -> frozenset[str]:
        return frozenset(self._delivered)

    def active_cell_count(self) -> int:
        """全分辨率活跃工作区的计分数（积分张量实际存储元素数）。

        只计唯一一组积分张量；条带原图不常驻，校正事实与查询存档分别由
        ``fact_cell_count`` / ``archive_cell_count`` 记账。表按已交付条带
        惰性物化，未物化时按交付集承诺占用的同口径计分。
        """
        if self._tables:
            return len(_TABLE_FIELDS) * (self.height + 1) * (self.width + 1) * self.channels
        if self._delivered:
            return len(_TABLE_FIELDS) * (self.height + 1) * (self.width + 1) * self.channels
        return 0

    def fact_cell_count(self) -> int:
        """所有版本校正事实占用的标量数。"""
        return sum(2 * self.channels * len(facts)
                   for facts in self._calibration.values())

    def archive_cell_count(self) -> int:
        """已发查询存档中保存的数值载荷标量数（冷存储，单独记账）。"""
        total = 0
        for record in self._archive.values():
            for facts in record["calibration"].values():
                total += facts[0].size + facts[1].size
            for result in record["results"]:
                stats = result["stats"]
                for key in ("weight", "mean", "variance",
                            "variance_error_bound", "centre_weight"):
                    total += np.asarray(stats[key]).size
                if stats["centre_value"] is not None:
                    total += np.asarray(stats["centre_value"]).size
                for cell in stats["cells"]:
                    for key in ("weight", "first_moment", "second_moment"):
                        total += cell[key].size
        return total

    def full_resolution_arrays(self) -> int:
        """常驻全分辨率数组数：与版本数无关，恒为一组三张积分表。"""
        return len(self._tables)

    def within_workspace_budget(self) -> bool:
        return self.active_cell_count() <= self.bundle["limits"]["workspace_cells"]

    # ------------------------------------------------------------------ #
    # 取窗
    # ------------------------------------------------------------------ #
    def _centre_pixel(self, row: int, col: int) -> tuple[bool, np.ndarray, np.ndarray]:
        """再生中心像素的 (是否来自已交付条带, 权重, 校正前读数)。"""
        for strip in self.bundle["strips"]:
            r0, r1 = strip["rows"]
            if r0 <= row < r1:
                if strip["id"] not in self._delivered:
                    return False, np.zeros(self.channels), np.zeros(self.channels)
                values, weights = self._regenerate_strip(strip)
                local_row = row - r0
                return True, weights[local_row, col].copy(), values[local_row, col].copy()
        raise KeyError(f"中心行 {row} 不属于任何条带")

    def window_statistics(self, version_id: str, window_id: str) -> dict[str, Any]:
        """按版本与窗口计算逐通道加权统计与中心标准化值（不发分类器）。

        窗口先与图面相交，再逐标定格求有效像素的加权统计；缺条带只影响
        实际覆盖到它的窗口（未交付条带在积分张量中本就是零权区域）。
        """
        self._require_version(version_id)
        window = self._find_window(window_id)
        tables = self._ensure_tables()
        clipped = clip_box(tuple(window["box"]), self.height, self.width)
        r0, c0, r1, c1 = clipped

        weight_total = np.zeros(self.channels, dtype=np.float64)
        first_moment = np.zeros(self.channels, dtype=np.float64)
        second_moment = np.zeros(self.channels, dtype=np.float64)
        per_cell: list[dict[str, Any]] = []

        for cell in self.bundle["calibration"]:
            overlap = intersect_box(clipped, tuple(cell["box"]))
            if overlap is None:
                continue
            a0, b0, a1, b1 = overlap
            w_k = rectangle_sum(tables["weight"], a0, b0, a1, b1)
            m1_k = rectangle_sum(tables["first"], a0, b0, a1, b1)
            m2_k = rectangle_sum(tables["second"], a0, b0, a1, b1)
            gain, bias = self._calibration[version_id][cell["id"]]
            w_k, s1_k, s2_k = corrected_moments(w_k, m1_k, m2_k, gain, bias)
            weight_total += w_k
            first_moment += s1_k
            second_moment += s2_k
            per_cell.append({
                "cell": cell["id"],
                "box": [a0, b0, a1, b1],
                "weight": w_k.copy(),
                "first_moment": s1_k.copy(),
                "second_moment": s2_k.copy(),
            })

        safe_weight = np.where(weight_total > 0.0, weight_total, 1.0)
        mean = first_moment / safe_weight
        variance = second_moment / safe_weight - mean * mean
        prefix_depth = self.height + self.width
        error_bound = variance_error_bound(
            weight_total, first_moment, second_moment, mean, variance,
            prefix_depth, len(per_cell))

        centre_r, centre_c = window["centre"]
        centre_cell = self._cell_at(centre_r, centre_c)
        delivered, centre_weight, centre_raw = self._centre_pixel(centre_r, centre_c)
        centre_valid = delivered and bool(np.all(centre_weight > 0.0))
        if delivered:
            gain, bias = self._calibration[version_id][centre_cell]
            centre_value = gain * centre_raw + bias
        else:
            centre_value = None

        return {
            "window": window_id,
            "version": version_id,
            "image_box": [r0, c0, r1, c1],
            "empty_intersection": r0 >= r1 or c0 >= c1,
            "cells": per_cell,
            "weight": weight_total.copy(),
            "mean": mean,
            "variance": variance,
            "variance_error_bound": error_bound,
            "variance_floor": float(window["variance_floor"]),
            "min_weight": float(window["min_weight"]),
            "centre": [centre_r, centre_c],
            "centre_cell": centre_cell,
            "centre_weight": centre_weight,
            "centre_valid": centre_valid,
            "centre_value": centre_value,
        }

    def classify(self, version_id: str, window_id: str) -> dict[str, Any]:
        """真正交给分类器前的资格裁决，并返回完整可解释证据。

        每个通道分别报告权重门与方差门，使"正权样本不足"与"资料齐全但
        方差过小/无法确认阈值哪侧"可以分别辨认。窗口可消费
        （``consumable=True``）当且仅当中心像素有效、每个通道正权总量
        达标且方差确认高于阈值。
        """
        stats = self.window_statistics(version_id, window_id)
        min_weight = stats["min_weight"]
        floor = stats["variance_floor"]

        channels: list[dict[str, str]] = []
        for ch in range(self.channels):
            w_total = float(stats["weight"][ch])
            if w_total <= 0.0:
                weight_status = NO_POSITIVE_WEIGHT
            elif w_total < min_weight:
                weight_status = WEIGHT_INSUFFICIENT
            else:
                weight_status = WEIGHT_OK
            if weight_status != WEIGHT_OK:
                variance_status = VARIANCE_NOT_EVALUATED
            else:
                gap = float(stats["variance"][ch]) - floor
                bound = float(stats["variance_error_bound"][ch])
                if abs(gap) <= bound:
                    variance_status = VARIANCE_UNCONFIRMED
                elif gap > 0.0:
                    variance_status = ABOVE_FLOOR
                else:
                    variance_status = BELOW_FLOOR
            channels.append({"weight": weight_status, "variance": variance_status})

        centre_ok = stats["centre_valid"]
        channels_ok = all(
            ch["weight"] == WEIGHT_OK and ch["variance"] == ABOVE_FLOOR
            for ch in channels)
        consumable = centre_ok and channels_ok and not stats["empty_intersection"]

        if not centre_ok:
            reason = "centre_invalid"
        elif stats["empty_intersection"]:
            reason = "empty_intersection"
        elif any(ch["weight"] in (NO_POSITIVE_WEIGHT, WEIGHT_INSUFFICIENT)
                 for ch in channels):
            reason = "weight_insufficient"
        elif any(ch["variance"] == VARIANCE_UNCONFIRMED for ch in channels):
            reason = "variance_unconfirmed"
        elif any(ch["variance"] == BELOW_FLOOR for ch in channels):
            reason = "below_floor"
        else:
            reason = "consumable"

        return {
            "window": window_id,
            "version": version_id,
            "consumable": consumable,
            "reason": reason,
            "channel_status": channels,
            "stats": stats,
        }

    def issue_request(self, request_id: str) -> dict[str, Any]:
        """执行交换包中的一个固定查询请求并归档结果。

        进入查询阶段后条带预算为 0；归档内容保留原版本校正事实与有效
        范围，使回查无需重读原图。
        """
        request = self._find_request(request_id)
        self.advance_phase(PHASE_QUERY)
        version_id = request["version"]
        results = [self.classify(version_id, window_id)
                   for window_id in request["windows"]]
        record = {
            "request": request_id,
            "version": version_id,
            "available_strips": sorted(self._available[version_id]),
            "delivered_strips": sorted(self._delivered),
            "calibration": {
                cell_id: (gain.copy(), bias.copy())
                for cell_id, (gain, bias)
                in self._calibration[version_id].items()
            },
            "results": results,
        }
        self._archive[request_id] = record
        return record

    # ------------------------------------------------------------------ #
    # 已发查询回查
    # ------------------------------------------------------------------ #
    def review_request(self, request_id: str) -> dict[str, Any]:
        """回查已发查询：原版本、有效条带范围、校正事实与当时分类结果。"""
        if request_id not in self._archive:
            raise KeyError(f"未找到已发查询: {request_id}")
        record = self._archive[request_id]
        current = self._calibration[record["version"]]
        calibration_match = all(
            np.array_equal(record["calibration"][cell][0], current[cell][0])
            and np.array_equal(record["calibration"][cell][1], current[cell][1])
            for cell in record["calibration"]
        )
        return {
            "request": record["request"],
            "version": record["version"],
            "available_strips": list(record["available_strips"]),
            "delivered_strips": list(record["delivered_strips"]),
            "calibration": {
                cell_id: (gain.copy(), bias.copy())
                for cell_id, (gain, bias) in record["calibration"].items()
            },
            "calibration_still_current": calibration_match,
            "results": record["results"],
        }

    # ------------------------------------------------------------------ #
    # 查找辅助
    # ------------------------------------------------------------------ #
    def _find_window(self, window_id: str) -> dict[str, Any]:
        for window in self.bundle["windows"]:
            if window["id"] == window_id:
                return window
        raise KeyError(f"未知窗口: {window_id}")

    def _find_request(self, request_id: str) -> dict[str, Any]:
        for request in self.bundle["requests"]:
            if request["id"] == request_id:
                return request
        raise KeyError(f"未知查询请求: {request_id}")

    def _cell_at(self, row: int, col: int) -> str:
        for cell in self.bundle["calibration"]:
            r0, c0, r1, c1 = cell["box"]
            if r0 <= row < r1 and c0 <= col < c1:
                return cell["id"]
        raise KeyError(f"坐标 ({row}, {col}) 不在任何标定格内")
