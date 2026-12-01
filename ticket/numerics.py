"""分块积分张量与逐通道加权统计（纯 CPU、确定性 NumPy）。

校正事实（逐格逐通道仿射 ``y = gain * x + bias``）只在取窗时作用于
原始加权矩，因此工作区从不保存任何标定版本的全分辨率校正图。对一个
与窗口相交的标定格 k，其校正后矩由校正前矩直接得到：

    W_k        = Σw
    S1_k(y)    = gain_k * M1_k + bias_k * W_k
    S2_k(y²)   = gain_k² * M2_k + 2 * gain_k * bias_k * M1_k + bias_k² * W_k

多格相交时先按格汇总再相加，绝不把一侧的校正后均值与另一侧的校正前
平方量混算。方差按"同权重的中心二阶矩"定义：

    var = S2/W − (S1/W)²
"""

from __future__ import annotations

import numpy as np

EPS = np.finfo(np.float64).eps

# 权重门状态。
WEIGHT_OK = "weight_ok"                          # 正权总量达标
WEIGHT_INSUFFICIENT = "weight_insufficient"      # 正权样本不足
NO_POSITIVE_WEIGHT = "no_positive_weight"        # 该通道没有任何正权像素
# 方差门状态（仅在权重门通过后评估）。
BELOW_FLOOR = "below_floor"                      # 资料齐全，方差确认不高于阈值
ABOVE_FLOOR = "above_floor"                      # 资料齐全，方差确认高于阈值
VARIANCE_UNCONFIRMED = "unconfirmed"             # 数值证据无法确定阈值哪侧
VARIANCE_NOT_EVALUATED = "not_evaluated"         # 权重门未通过，方差不解读


def summed_area_table(field: np.ndarray) -> np.ndarray:
    """返回带零边的二维分块积分张量，末维为通道。

    输出形状 ``(H+1, W+1, C)``，第 0 行/列恒为 0。
    """
    height, width, _ = field.shape
    table = np.zeros((height + 1, width + 1, field.shape[2]), dtype=np.float64)
    table[1:, 1:] = field
    table = np.cumsum(table, axis=0, out=table)
    table = np.cumsum(table, axis=1, out=table)
    return table


def rectangle_sum(table: np.ndarray,
                  r0: int, c0: int, r1: int, c1: int) -> np.ndarray:
    """半开矩形 [r0, r1) × [c0, c1) 的逐通道和。"""
    return table[r1, c1] - table[r0, c1] - table[r1, c0] + table[r0, c0]


def intersect_box(box_a: tuple[int, int, int, int],
                  box_b: tuple[int, int, int, int]
                  ) -> tuple[int, int, int, int] | None:
    """两个半开框的交集；不相交时返回 None。"""
    r0 = max(box_a[0], box_b[0])
    c0 = max(box_a[1], box_b[1])
    r1 = min(box_a[2], box_b[2])
    c1 = min(box_a[3], box_b[3])
    if r0 >= r1 or c0 >= c1:
        return None
    return r0, c0, r1, c1


def clip_box(box: tuple[int, int, int, int],
             height: int, width: int) -> tuple[int, int, int, int]:
    """窗口与图面相交后的半开框。"""
    r0, c0, r1, c1 = box
    r0 = min(max(r0, 0), height)
    c0 = min(max(c0, 0), width)
    r1 = min(max(r1, 0), height)
    c1 = min(max(c1, 0), width)
    return r0, c0, r1, c1


def corrected_moments(weight: np.ndarray,
                      raw_first: np.ndarray,
                      raw_second: np.ndarray,
                      gain: np.ndarray,
                      bias: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把一个相交格内的校正前加权矩换算为校正后的 (W, S1, S2)。"""
    s1 = gain * raw_first + bias * weight
    s2 = gain * gain * raw_second + 2.0 * gain * bias * raw_first + bias * bias * weight
    return weight, s1, s2


def variance_error_bound(weight_total: np.ndarray,
                         first_moment: np.ndarray,
                         second_moment: np.ndarray,
                         mean: np.ndarray,
                         variance: np.ndarray,
                         prefix_depth: int,
                         cell_count: int) -> np.ndarray:
    """方差估计的保守 IEEE-754 绝对误差上界（逐通道）。

    覆盖积分表累加、矩形四元求值、逐格仿射与跨格求和、除法与平方相减
    各环节的舍入。该界只用于回答"阈值落不落在数值误差带内"，不改变
    点估计本身。
    """
    safe_weight = np.where(weight_total > 0.0, weight_total, 1.0)
    # 每个矩经历的有效加法数：前缀路径深度 + 矩形/仿射/跨格的固定开销。
    additions = prefix_depth + 4.0 + 4.0 * cell_count + 2.0 * cell_count
    gamma = additions * EPS / (1.0 - additions * EPS)
    abs_first = np.abs(first_moment) / safe_weight
    abs_second = np.abs(second_moment) / safe_weight
    moment_band = gamma * (abs_second + abs_first + 1.0)
    arithmetic_band = EPS * (np.abs(mean) ** 2 + np.abs(variance) + 1.0)
    return 4.0 * moment_band + 8.0 * arithmetic_band + 2.0 * EPS
