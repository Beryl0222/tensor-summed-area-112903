"""分块积分张量工作区（票面条带拼接）。

同一入口可服务任意图面与标定分割：调用方提交交换包，工作区在 CPU 上
维护一次构建、可重复查询的分块积分张量（summed-area tables），并按版本
保存校正事实与有效范围，使已发查询可离线回查。
"""

from .parser import BundleError, load_bundle, materialize_strip
from .workspace import (
    PHASE_BUILD,
    PHASE_CORRECTION,
    PHASE_QUERY,
    PhaseError,
    ReadBudgetExceeded,
    TicketWorkspace,
)
from .numerics import (
    ABOVE_FLOOR,
    BELOW_FLOOR,
    NO_POSITIVE_WEIGHT,
    VARIANCE_NOT_EVALUATED,
    VARIANCE_UNCONFIRMED,
    WEIGHT_INSUFFICIENT,
    WEIGHT_OK,
)

__all__ = [
    "BundleError",
    "load_bundle",
    "materialize_strip",
    "PhaseError",
    "ReadBudgetExceeded",
    "TicketWorkspace",
    "PHASE_BUILD",
    "PHASE_CORRECTION",
    "PHASE_QUERY",
    "ABOVE_FLOOR",
    "BELOW_FLOOR",
    "NO_POSITIVE_WEIGHT",
    "VARIANCE_NOT_EVALUATED",
    "VARIANCE_UNCONFIRMED",
    "WEIGHT_INSUFFICIENT",
    "WEIGHT_OK",
]
