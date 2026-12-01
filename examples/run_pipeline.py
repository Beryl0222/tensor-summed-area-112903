"""端到端示例：构建 -> 更正 -> 取窗 -> 回查。

运行：python3 examples/run_pipeline.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ticket import TicketWorkspace  # noqa: E402

BUNDLE = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"


def main() -> None:
    ws = TicketWorkspace(BUNDLE)

    # 初建：只读取首批交付的条带（north、end）。
    ws.deliver_available("v0")
    print("初建后已交付:", sorted(ws.delivered_strips),
          "读取计数:", ws.reads_used)

    # 更正阶段：补交 mid，读取预算只允许 1 次。
    ws.advance_phase("correction")
    ws.deliver_available("v1")
    print("更正后已交付:", sorted(ws.delivered_strips),
          "读取计数:", ws.reads_used)

    # 第一份查询：v1。
    first = ws.issue_request("exposure-check")
    print("\n查询 exposure-check (版本", first["version"] + ")")
    for result in first["results"]:
        stats = result["stats"]
        print(f"  窗口 {result['window']}: 可消费={result['consumable']} "
              f"原因={result['reason']}")
        for ch, status in enumerate(result["channel_status"]):
            print(f"    通道{ch} 权重门={status['weight']} "
                  f"方差门={status['variance']} "
                  f"有效权重={stats['weight'][ch]:.4f} "
                  f"方差={stats['variance'][ch]:.4f}")

    # 第二份查询：v2，C0 黑位更正使跨格窗 dark-edge 的通道0 翻转资格。
    second = ws.issue_request("current-check")
    print("\n查询 current-check (版本", second["version"] + ")")
    for result in second["results"]:
        print(f"  窗口 {result['window']}: 可消费={result['consumable']} "
              f"原因={result['reason']}")

    # 离线回查第一份查询的原版本解释，无需重读任何条带原图。
    review = ws.review_request("exposure-check")
    print("\n回查 exposure-check: 版本", review["version"],
          "校正事实仍为最新:", review["calibration_still_current"])
    print("  当时 C0 偏置:", review["calibration"]["C0"][1])

    print("\n活跃全分辨率数组数:", ws.full_resolution_arrays(),
          "（恒为一组三张积分表，与版本数无关）")
    print("活跃计分数:", ws.active_cell_count(),
          "/ 预算", ws.bundle["limits"]["workspace_cells"])


if __name__ == "__main__":
    main()
