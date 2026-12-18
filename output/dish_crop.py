#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""培养皿去壁裁切 CLI —— 光滑闭合曲线版（允许形变，不强制正圆）

用法:
    python dish_crop.py 图.jpg                  # 输出到脚本同级 out/ 目录
    python dish_crop.py 图.jpg -o 输出目录
    python dish_crop.py 图.jpg --clear 6        # 加大/减小与皿壁的间隙
    python dish_crop.py 图.jpg --edge drop      # 把切口穿过的细胞整块剔除

算法与本地测试站（app/pipeline.py）完全一致，这里只是命令行外壳。
输出：cells_only_white.png / .jpg、cells_only_transparent.png、verify_overview.jpg、crop_params.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_CANDIDATES = [os.path.join(HERE, "..", "app"), os.path.join(HERE, "app"),
               HERE, os.path.join(HERE, "..")]
for _p in _CANDIDATES:
    _p = os.path.abspath(_p)
    if os.path.exists(os.path.join(_p, "pipeline.py")):
        sys.path.insert(0, _p)
        break
else:
    sys.exit("找不到 pipeline.py：请保持本脚本与 app/ 目录的相对位置，或把 app/pipeline.py 放到同目录。")

import pipeline  # noqa: E402


def _write(path, im, quality=None):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg"):
        ok, buf = cv2.imencode(ext, im, [cv2.IMWRITE_JPEG_QUALITY, quality or 97])
    else:
        ok, buf = cv2.imencode(ext, im)
    if not ok:
        raise RuntimeError("编码失败: " + path)
    with open(path, "wb") as f:
        f.write(buf.tobytes())


def _overview(img, res, out_path):
    """左：原图 + 绿圈；右：裁切结果，等宽拼接"""
    H, W = img.shape[:2]
    left = img.copy()
    cv2.polylines(left, [res["poly"].astype(np.int32)], True, (0, 190, 0), max(2, W // 420), cv2.LINE_AA)

    white = res["white"]
    side = max(W, H)
    right = np.full((side, side, 3), 255, np.uint8)
    oy = (side - white.shape[0]) // 2
    ox = (side - white.shape[1]) // 2
    right[oy:oy + white.shape[0], ox:ox + white.shape[1]] = white

    h = 760

    def fit(im):
        f = h / im.shape[0]
        return cv2.resize(im, (int(im.shape[1] * f), h), interpolation=cv2.INTER_AREA)

    l, r = fit(left), fit(right)
    gap = np.full((h, 14, 3), 255, np.uint8)
    bar = np.full((40, l.shape[1] + r.shape[1] + 14, 3), 255, np.uint8)
    cv2.putText(bar, "ORIGINAL  (green = cut curve)", (10, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (60, 60, 60), 2, cv2.LINE_AA)
    cv2.putText(bar, "RESULT  (smooth cut, rim removed)", (l.shape[1] + 24, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (30, 110, 30), 2, cv2.LINE_AA)
    _write(out_path, np.vstack([bar, np.hstack([l, gap, r])]), 90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="源图路径")
    ap.add_argument("-o", "--out", default=os.path.join(HERE, "out"), help="输出目录")
    ap.add_argument("--clear", type=float, default=6.0,
                    help="与皿壁的间隙(px)，默认 6；越小保留的边缘细胞越多")
    ap.add_argument("--edge", choices=("keep", "drop"), default="keep",
                    help="keep=保留被圆切到的细胞(默认)  drop=整块剔除")
    args = ap.parse_args()

    if not os.path.exists(args.src):
        sys.exit("文件不存在: " + args.src)

    img = cv2.imdecode(np.fromfile(args.src, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit("图片解码失败（路径含中文时也要用这种方式读，已处理）: " + args.src)

    res = pipeline.process(img, clear=args.clear, edge=args.edge)
    if not res.get("ok"):
        sys.exit("处理失败: " + str(res.get("error")))

    os.makedirs(args.out, exist_ok=True)
    _write(os.path.join(args.out, "cells_only_white.png"), res["white"])
    _write(os.path.join(args.out, "cells_only_white.jpg"), res["white"], 97)
    _write(os.path.join(args.out, "cells_only_transparent.png"), res["rgba"])
    _overview(img, res, os.path.join(args.out, "verify_overview.jpg"))

    m = res["metrics"]
    info = {
        "source": os.path.basename(args.src),
        "shape": "smooth",
        "center": [round(v, 1) for v in res["center"]],
        "diameter": m["diameter"],
        "size_wxh": m["size"],
        "deform_px": m.get("deform_px", 0.0),
        "clearance_px": args.clear,
        "border_gray": round(m["border_gray"], 1),
        "interior_gray": round(m["interior_gray"], 1),
        "delta": round(m["delta"], 1),
        "dark_frac": round(m.get("dark_frac", 0.0), 3),
        "edge_mode": res.get("edge", args.edge),
        "edge_clipped": res.get("clipped", 0),
        "dropped_cells": len(res["dropped"]),
        "dropped_xy": [d[:2] for d in res["dropped"]],
        "warn": res.get("warn"),
    }
    with open(os.path.join(args.out, "crop_params.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    print(f"[ok] 光滑曲线 ⌀等效{m['diameter']}px  尺寸 {m['size'][0]}x{m['size'][1]}  中心 {res['center'][0]:.0f},{res['center'][1]:.0f}  形变±{m.get('deform_px', 0):.1f}px")
    print(f"[ok] 边界带灰度 {m['border_gray']:.1f} vs 皿内 {m['interior_gray']:.1f}  (差 {m['delta']:+.1f})")
    if res.get("edge", "keep") == "drop":
        print(f"[ok] 边缘细胞整块剔除 {len(res['dropped'])} 个")
    else:
        print(f"[ok] 边缘细胞被切口切到 {res.get('clipped', 0)} 个（已保留，未删除）")
    if res.get("warn"):
        print("[!] " + res["warn"])
    print(f"[ok] 输出目录: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
