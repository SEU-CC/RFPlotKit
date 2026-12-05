# RFPlotKit

[![CI](https://github.com/SEU-CC/RFPlotKit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/SEU-CC/RFPlotKit/actions/workflows/ci.yml)
[![MIT License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)

RFPlotKit 是轻量级射频数据分析与科研绘图工具。它读取 Touchstone 多端口网络和 CSV 扫频数据，绘制 S 参数、增益、噪声系数、输出功率和效率，支持多候选曲线对比。

## 快速开始

需要 Python 3.11 或更新版本。在仓库根目录运行：

```sh
python -m pip install .
python examples/generate_examples.py
rfplotkit metrics build/demo/analytical_lpf_9ghz.s2p --s 1 1 --threshold -10 --relation below --output build/demo/match_band.csv
```

三个可复现案例包括解析低通滤波器、合成放大器和合成正交耦合器。曲线支持 PNG、SVG、PDF，频带统计和带宽可导出 CSV、JSON。[API、CLI 示例及效果图](README.md#quick-start)。

`S(out, in)` 采用从 1 开始的端口编号。S 参数幅度为 `20 log10(|S|)`，回波损耗为 `-20 log10(|Sii|)`。绝对阈值和相对峰值阈值分别计算，断开的频带单独报告，在扫频或分析窗口边缘截断的带宽报告下界。正交耦合器采用 B 相对 A 的幅度不平衡及相位误差，支持用户指定端口和目标相位。CSV 的 dB、dBm 和百分比数值保留原单位，窗口统计要求覆盖完整且参与插值的数据有限。

运行依赖 NumPy、Matplotlib 和 scikit-rf。RFPlotKit 采用 [MIT 许可证](LICENSE)。
