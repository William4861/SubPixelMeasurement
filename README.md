# 基于 OpenCV C++ 的高精度亚像素尺寸测量系统

[![Language: C++17](https://img.shields.io/badge/C++-17-blue?logo=cplusplus)](https://isocpp.org/)
[![Language: Python 3](https://img.shields.io/badge/Python-3-blue?logo=python)](https://python.org/)
[![Library: OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv)](https://opencv.org/)
[![Platform: Windows & Linux](https://img.shields.io/badge/Platform-Windows%20|%20Linux-lightgrey)](./)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

> **独立实现高精度几何测量算法，利用 Canny 边缘检测与亚像素级插值算法，完成工件尺寸的精确测量与物理尺寸标定换算。**

---

## 项目简介

本项目面向 **3C 电子** 和 **机械加工** 行业，实现对金属垫片 / 圆环形工件 **外圆直径** 和 **内孔直径** 的亚像素级高精度自动测量。

核心思路：先通过 Canny 检测像素级边缘，再利用 `cornerSubPix` 进行亚像素插值将精度推到小数点后，配合 `fitEllipse` 椭圆拟合还原几何参数，最后通过标定系数将像素尺寸转换为物理尺寸（mm）。

## 效果展示

```
SUB-PIXEL HIGH PRECISION MEASUREMENT REPORT
============================================
Calibration: 0.050 mm/pixel
--------------------------------------------
OUTER CIRCLE:  Diameter = 20.0015 mm   (理论 20.00 mm，误差 0.0075%)
INNER HOLE:    Diameter = 7.9971 mm    (理论 8.00 mm，误差 0.036%)
Center:        (400.00, 299.99) px     (理论 (400, 300))
============================================
```

## 算法流程

```
 imread → cvtColor(GRAY) → GaussianBlur
                                      ↓
                               Canny(40, 120)
                                      ↓
                        approxPolyDP → cornerSubPix(亚像素)
                                      ↓
                               fitEllipse(椭圆拟合)
                                      ↓
                            像素 × 0.05 = 物理尺寸(mm)
                                      ↓
                    ellipse + putText → 标注结果图
```

## 项目结构

```
SubPixelMeasurement/
├── src/                          ← C++ 源码
│   ├── SubPixelMeasurement.h     # 测量类定义（API）
│   ├── SubPixelMeasurement.cpp   # 核心算法实现
│   └── main.cpp                  # 主程序入口
├── python/                       ← Python 验证版
│   ├── subpixel_measure.py       # Python 版测量（与C++逻辑一致）
│   └── generate_test_image.py    # 模拟金属垫片测试图生成器
├── images/                       ← 测试图片
│   ├── gasket_test.png           # 生成的测试图
│   └── gasket_measured.png       # 测量标注结果图
├── CMakeLists.txt                # CMake 构建配置
├── LICENSE                       # MIT 许可证
├── .gitignore                    # Git 忽略规则
└── README.md                     # 本文件
```

## 环境依赖

| 依赖 | 版本 | 用途 |
|------|------|------|
| OpenCV | ≥ 4.0 | 图像处理、边缘检测、亚像素提取 |
| CMake | ≥ 3.10 | C++ 项目构建 |
| C++ 编译器 | MSVC / GCC / Clang | C++17 编译 |
| Python | ≥ 3.7 | 验证版（可选） |

## 快速开始

### Python 验证版（无需编译，直接体验）

```bash
cd python
python generate_test_image.py         # 生成测试图 → ../images/gasket_test.png
python subpixel_measure.py            # 运行测量 → ../images/gasket_measured.png
```

### C++ 生产版（需安装 OpenCV C++ SDK）

```bash
# Windows
cmake -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
.\build\Release\subpixel_measure.exe images/gasket_test.png images/gasket_measured.png

# Linux / macOS
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
./build/subpixel_measure images/gasket_test.png images/gasket_measured.png
```

## API 示例

```cpp
#include "src/SubPixelMeasurement.h"

SubPixelMeasurement measurer(0.05);                     // 1 px = 0.05 mm
measurer.setCannyThresholds(40.0, 120.0);

MeasurementResult result = measurer.measure("images/gasket_test.png");
measurer.printMeasurementReport(result);                // 打印报告
measurer.saveAnnotatedImage("images/output.png", result);// 保存标注图
```

```python
import sys; sys.path.append("python")
from subpixel_measure import SubPixelMeasurement

measurer = SubPixelMeasurement(mm_per_pixel=0.05)
result = measurer.measure("images/gasket_test.png")
measurer.print_report(result)
measurer.save_annotated_image("images/output.png", result)
```

## 适用场景

- 3C 电子产品零部件尺寸检测
- 机械加工工件（垫片、轴承、法兰）内外径测量
- 圆孔 / 圆形零件的高精度机器视觉测量
- 配合 VisionMaster / Halcon 等视觉平台

---

## License

MIT License