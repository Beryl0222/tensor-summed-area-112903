# 条带积分读写数据

票面扫描用不同宽度的曝光、标定片和检测窗口，横纵坐标共享同一图像空间。

`inputs/exchange.json` 是可离线使用的合成交换包，字段及单位见 [交换格式](交换格式.md)。解析交换包不需要设备、模型权重或额外数据。依赖使用 Python 3.11 与 NumPy 2.2.6。

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

已准备的测试检查交换包内容及 NumPy 对这些输入的解读。
