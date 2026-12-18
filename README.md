# 培养皿去壁裁切工具

[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8%2B-3776ab.svg?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5c3ee8.svg?logo=opencv&logoColor=white)](https://opencv.org/)
[![Flask](https://img.shields.io/badge/Flask-web-000000.svg?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)

> **EN:** Crops the petri-dish glass wall away along a smooth fitted curve (constant gap, zero residue) and outputs clean cell-only images. Web UI + CLI.

自动裁掉培养皿玻璃壁、只保留皿内细胞的图像预处理工具。用于克隆形成等实验的细胞计数前处理，要求边缘零残留、切口光滑。

提供两种用法：

- **Web 测试站**（`app/`）：拖入图片即可预览裁切效果，带拖动对比与放大校验
- **命令行脚本**（`output/dish_crop.py`）：可复用 CLI，支持 `--clear` 控制与皿壁的间隙

## 效果与指标

- 切口形状：沿皿壁内缘用稳健低阶傅里叶级数（0–4 阶谐波，最小二乘 + Tukey 迭代重加权）拟合光滑闭合曲线，允许椭圆 / 轻微不规则形变，不强制正圆
- 恒定间隙：沿径向内缩 `clear` 像素，保证切口处处与玻璃保持间隙、零残留
- 玻璃掩膜：自适应阈值 + 环带限制 + 剔除深蓝细胞像素 + 形态学闭运算取最大连通域
- 贴壁细胞：被切口穿过的细胞整块剔除并用 `cv2.inpaint` 修补背景，界面会给出提示
- 输出：白底 / 透明底双版本 PNG/JPG，叠加轮廓预览，以及指标（等效直径、形变幅度、边缘残留检测）

## 目录结构

```
app/
├─ pipeline.py      核心算法（被 CLI / Web 复用）
├─ server.py        本地测试站（Flask），API：POST /api/process、/api/sample
├─ batch.py         批量裁切入口
├─ static/index.html 单页前端
├─ 启动测试站.bat
└─ 批量裁切.bat
output/
└─ dish_crop.py     独立 CLI 脚本
```

## 运行 Web 测试站

```bash
cd app
python server.py            # http://127.0.0.1:8000
```

依赖：Python 3.8+、`flask`、`opencv-python`、`numpy`。

## 运行命令行裁切

```bash
python output/dish_crop.py <图片路径> --clear 13
```

## 说明

- 仓库不包含打包成品（`dist/`）与批量运行记录（`runs/`、`work/`），均已在 `.gitignore` 中排除。
- 培养皿玻璃壁半径存在起伏（非正圆），直接用圆拟合会多丢约 7% 面积，因此采用径向梯度 + 光滑曲线拟合。


---

## ⭐ 支持这个项目

如果它帮你省下了时间，欢迎点个 **Star**，也欢迎提 Issue 或 PR —— 这能让更多需要它的人看到。

- License: [MIT](./LICENSE)
