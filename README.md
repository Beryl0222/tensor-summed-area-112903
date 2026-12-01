# 条带积分读写数据

票面扫描用不同宽度的曝光、标定片和检测窗口，横纵坐标共享同一图像空间。

`inputs/exchange.json` 是可离线使用的合成交换包，字段及单位见 [交换格式](交换格式.md)。解析交换包不需要设备、模型权重或额外数据。依赖使用 Python 3.11 与 NumPy 2.2.6。

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 examples/run_pipeline.py
```

## 设计要点

`ticket` 包给分类器提供一个可在 CPU 上重复查询的分块积分张量工作区，
入口 `TicketWorkspace` 对任意图面与标定分割都适用（见
`tests/test_other_image.py` 中几何不同的合成包）。

### 一次构建、重复取窗的积分张量

条带原图读入后即折叠进**唯一一组**三张分块积分张量（summed-area table）：
权重和、加权一阶矩、加权二阶矩，带零边、形状 `(H+1, W+1, C)`。取窗只做
常数次矩形四元求值，复杂度与窗口面积无关。工作区不保留条带原图；已读条带
可凭种子等本机索引确定性再生（见交换格式），再生不再计 source read。

### 不跨格混算矩

窗口先与图面相交，再逐标定格把校正前矩换算成校正后矩（`y = gain*x + bias`）：

```
S1 = gain*M1 + bias*W
S2 = gain²*M2 + 2*gain*bias*M1 + bias²*W
```

各格先各自完成仿射再相加，因此不会把一侧的校正后均值与另一侧的校正前
平方量混在一起。方差按同权重的中心二阶矩定义：`var = S2/W − (S1/W)²`。
中心像素单独按其所属格标准化。

### 两类失败分别辨认

每个通道分别报告**权重门**与**方差门**：

- 权重门：`no_positive_weight`（无正权像素）/ `weight_insufficient`
  （正权总量低于 `min_weight`）/ `weight_ok`；
- 权重门不通过时方差门为 `not_evaluated`；通过后才判 `above_floor` /
  `below_floor` / `unconfirmed`。

`unconfirmed` 表示亮度很大、真实波动很小，方差与阈值的差距落在保守的
IEEE-754 误差带内，数值证据无法证明阈值哪侧——该窗不发给分类器。

### 生命周期与读取预算

阶段只能向前推进：`build`（初建）→ `correction`（更正）→ `query`（查询）。
`limits.source_reads` 依次限定三阶段可读条带次数，查询阶段为 0，因此取窗
永不重读原图。缺条带只影响实际覆盖到它的窗口（未交付区域在表中为零权）。
某个格的黑位更正只改该格的校正事实小向量；整窗位于一个格内时公共平移
只改均值、方差逐位不变，跨格窗口则可能因此改变分类资格。

### 存储与回查

- 常驻全分辨率结构恒为三张积分表（本样例 252 个标量 ≤ `workspace_cells=256`），
  不按标定版本保存全分辨率校正图；
- 版本校正事实只存逐格逐通道的 (gain, bias) 小向量；
- 已发查询通过 `issue_request` 归档原版本、有效条带范围、校正事实与分类
  证据，`review_request` 可离线回查，并标注校正事实此后是否被改动。

## 包结构

| 模块 | 职责 |
| --- | --- |
| `ticket/parser.py` | 交换包校验、条带读数与权重的确定性重建 |
| `ticket/numerics.py` | 积分张量、矩形求值、逐格矩仿射、误差带与状态常量 |
| `ticket/workspace.py` | 生命周期、读取预算、取窗、分类裁决、归档与回查 |
