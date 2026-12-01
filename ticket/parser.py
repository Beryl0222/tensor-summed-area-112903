"""交换包解析与条带原图的确定性重建。

条带原图不会长期保存：仅在允许读取条带的阶段（初建、更正）按需重建，
随即折叠进积分张量。重建规则见 ``交换格式.md``：

* ``default_rng(seed)`` 先取整数 [−2, 3)，乘 1e-4 后加基准得到读数；
* 同一随机流再取整数 [0, 4)，除以 3 得到逐像素权重；
* 权重 0 表示该像素无可用读数。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class BundleError(ValueError):
    """交换包结构或语义不合法。"""


def load_bundle(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    """读取并校验交换包，返回规范化后的字典。

    ``source`` 可以是 JSON 路径，也可以是已解析的字典。
    """
    if isinstance(source, (str, Path)):
        bundle = json.loads(Path(source).read_text(encoding="utf-8"))
    elif isinstance(source, dict):
        bundle = source
    else:
        raise BundleError(f"无法识别的交换包来源类型: {type(source)!r}")

    required = ["shape", "strips", "calibration", "versions",
                "windows", "limits", "requests"]
    missing = [key for key in required if key not in bundle]
    if missing:
        raise BundleError(f"交换包缺少字段: {missing}")

    shape = bundle["shape"]
    if len(shape) != 3 or any(not isinstance(x, int) or x <= 0 for x in shape):
        raise BundleError("shape 须为三个正整数 (行, 列, 通道)")
    height, width, channels = shape

    strips = bundle["strips"]
    if not strips:
        raise BundleError("至少需要一个条带")
    cursor = 0
    strip_ids: set[str] = set()
    for strip in strips:
        for key in ("id", "rows", "baseline", "seed"):
            if key not in strip:
                raise BundleError(f"条带缺少字段 {key}")
        r0, r1 = strip["rows"]
        if not (0 <= r0 < r1 <= height) or r0 != cursor:
            raise BundleError(
                f"条带 {strip['id']} 的行范围 {strip['rows']} 须从 {cursor} "
                "起、互不重叠且覆盖图面高度")
        if strip["id"] in strip_ids:
            raise BundleError(f"条带 id 重复: {strip['id']}")
        strip_ids.add(strip["id"])
        cursor = r1
    if cursor != height:
        raise BundleError("条带须覆盖全部图面行")

    calibration = bundle["calibration"]
    if not calibration:
        raise BundleError("至少需要一个标定格")
    cell_ids: set[str] = set()
    covered = np.zeros((height, width), dtype=bool)
    for cell in calibration:
        for key in ("id", "box", "gain", "bias"):
            if key not in cell:
                raise BundleError(f"标定格缺少字段 {key}")
        r0, c0, r1, c1 = cell["box"]
        if not (0 <= r0 < r1 <= height and 0 <= c0 < c1 <= width):
            raise BundleError(f"标定格 {cell['id']} 的框越界或为空")
        if len(cell["gain"]) != channels or len(cell["bias"]) != channels:
            raise BundleError(f"标定格 {cell['id']} 的增益/偏置须逐通道给出")
        if covered[r0:r1, c0:c1].any():
            raise BundleError(f"标定格 {cell['id']} 与其它格重叠")
        covered[r0:r1, c0:c1] = True
        if cell["id"] in cell_ids:
            raise BundleError(f"标定格 id 重复: {cell['id']}")
        cell_ids.add(cell["id"])
    if not covered.all():
        raise BundleError("标定格须无重叠且覆盖全图")

    for version in bundle["versions"]:
        for key in ("id", "available"):
            if key not in version:
                raise BundleError("版本缺少 id 或 available")
        unknown = set(version["available"]) - strip_ids
        if unknown:
            raise BundleError(f"版本 {version['id']} 引用了未知条带: {sorted(unknown)}")
        for cell_id, repl in version.get("replace", {}).items():
            if cell_id not in cell_ids:
                raise BundleError(f"版本 {version['id']} 更正了未知标定格 {cell_id}")
            if len(repl["gain"]) != channels or len(repl["bias"]) != channels:
                raise BundleError(f"格 {cell_id} 的更正参数须逐通道给出")

    window_ids: set[str] = set()
    for window in bundle["windows"]:
        for key in ("id", "box", "centre", "min_weight", "variance_floor"):
            if key not in window:
                raise BundleError(f"窗口缺少字段 {key}")
        if window["id"] in window_ids:
            raise BundleError(f"窗口 id 重复: {window['id']}")
        window_ids.add(window["id"])
        if window["variance_floor"] < 0:
            raise BundleError("variance_floor 不能为负")
        cr, cc = window["centre"]
        if not (0 <= cr < height and 0 <= cc < width):
            raise BundleError(f"窗口 {window['id']} 的中心坐标越界")

    limits = bundle["limits"]
    for key in ("workspace_cells", "source_reads", "large_shape"):
        if key not in limits:
            raise BundleError(f"limits 缺少 {key}")
    reads = limits["source_reads"]
    if len(reads) != 3 or any(not isinstance(x, int) or x < 0 for x in reads):
        raise BundleError("source_reads 须为三个非负整数")

    version_ids = {v["id"] for v in bundle["versions"]}
    for request in bundle["requests"]:
        for key in ("id", "version", "windows"):
            if key not in request:
                raise BundleError("查询请求缺少字段")
        if request["version"] not in version_ids:
            raise BundleError(f"请求 {request['id']} 引用未知版本 {request['version']}")
        unknown = set(request["windows"]) - window_ids
        if unknown:
            raise BundleError(f"请求 {request['id']} 引用未知窗口: {sorted(unknown)}")

    return bundle


def materialize_strip(strip: dict[str, Any],
                      width: int,
                      channels: int) -> tuple[np.ndarray, np.ndarray]:
    """按随机流约定重建一条条带的读数与权重。

    返回 ``(values, weights)``，形状均为 ``(行数, width, channels)``。
    读数是校正前的原始量；权重为 [0, 1] 的浮点量，0 表示无读数。
    """
    r0, r1 = strip["rows"]
    rows = r1 - r0
    rng = np.random.default_rng(strip["seed"])
    values = (
        rng.integers(-2, 3, size=(rows, width, channels)).astype(np.float64)
        * 1e-4
        + float(strip["baseline"])
    )
    weights = rng.integers(0, 4, size=(rows, width, channels)).astype(np.float64) / 3.0
    return values, weights
