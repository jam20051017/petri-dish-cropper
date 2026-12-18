#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""培养皿去壁裁切 — 本地测试站"""
import io
import os
import sys
import time
import uuid

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory, send_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(ROOT)          # 项目根目录
RUNS = os.path.join(BASE, "runs")
os.makedirs(RUNS, exist_ok=True)

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def _find_sample():
    """示例图：优先包内 samples/，其次本机原图目录，最后项目根目录任意图片"""
    env = os.environ.get("DISH_SAMPLE")
    cands = [env] if env else []
    for d in (os.path.join(BASE, "samples"), os.path.join(BASE, "示例图")):
        if os.path.isdir(d):
            for fn in sorted(os.listdir(d)):
                if fn.lower().endswith(IMG_EXT):
                    cands.append(os.path.join(d, fn))
    cands.append(r"D:\1\AI训练-克隆截图\1.jpg")
    for p in cands:
        if p and os.path.isfile(p):
            return p
    return ""


SAMPLE = _find_sample()

app = Flask(__name__, static_folder=os.path.join(ROOT, "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024


def _enc(im, ext=".png", quality=95):
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, im, params)
    return buf.tobytes() if ok else b""


def _thumb(im, size=900):
    h, w = im.shape[:2]
    f = min(1.0, size / max(h, w))
    return cv2.resize(im, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA) if f < 1 else im


def _save(run_id, name, im, ext=".png", q=95):
    p = os.path.join(RUNS, run_id, name + ext)
    with open(p, "wb") as f:
        f.write(_enc(im, ext, q))
    return f"/runs/{run_id}/{name}{ext}"


@app.get("/")
def index():
    return send_from_directory(os.path.join(ROOT, "static"), "index.html")


@app.get("/runs/<run_id>/<path:fn>")
def run_file(run_id, fn):
    return send_from_directory(os.path.join(RUNS, run_id), fn)


def _run(img, clear, run_id, edge="keep"):
    t0 = time.time()
    res = pipeline.process(img, clear=clear, edge=edge)
    if not res.get("ok"):
        return jsonify({"ok": False, "error": res.get("error", "处理失败")}), 200
    os.makedirs(os.path.join(RUNS, run_id), exist_ok=True)
    white, rgba = res["white"], res["rgba"]

    # 与原图同尺寸的"结果对齐图"：用于拖动对比
    H, W = img.shape[:2]
    aligned = np.full((H, W, 3), 255, np.uint8)
    bx, by, bw, bh = res["bbox"]
    aligned[by:by + bh, bx:bx + bw] = white

    urls = {
        "white": _save(run_id, "cells_only_white", white, ".png"),
        "white_jpg": _save(run_id, "cells_only_white", white, ".jpg", 97),
        "transparent": _save(run_id, "cells_only_transparent", rgba, ".png"),
        "overlay": _save(run_id, "overlay", _thumb(res["overlay"], 1200), ".jpg", 92),
        "preview_before": _save(run_id, "preview_before", _thumb(img, 1000), ".jpg", 92),
        "preview_after": _save(run_id, "preview_after", _thumb(aligned, 1000), ".png"),
    }
    try:
        urls["zoom"] = _save(run_id, "zoom_before_after", pipeline.zoom_strip(img, res), ".png")
    except Exception:
        urls["zoom"] = None
    m = res["metrics"]
    return jsonify({
        "ok": True, "id": run_id, "urls": urls, "dropped": res["dropped"],
        "clipped": res.get("clipped", 0), "edge": res.get("edge", edge),
        "warn": res.get("warn"), "note": res.get("note"),
        "center": [round(v, 1) for v in res["center"]],
        "wall_r": [round(res["wall_r"][0], 1), round(res["wall_r"][1], 1)],
        "metrics": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in m.items()},
        "elapsed": round(time.time() - t0, 2),
    })


@app.post("/api/process")
def api_process():
    f = request.files.get("file")
    if f is None:
        return jsonify({"ok": False, "error": "没有收到图片"}), 200
    try:
        clear = float(request.form.get("clear", 6))
    except ValueError:
        clear = 6.0
    edge = request.form.get("edge", "keep")
    if edge not in ("keep", "drop"):
        edge = "keep"
    data = np.frombuffer(f.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"ok": False, "error": "图片解码失败，换 JPG/PNG 试试"}), 200
    return _run(img, clear, uuid.uuid4().hex[:8], edge)


@app.post("/api/sample")
def api_sample():
    if not SAMPLE or not os.path.exists(SAMPLE):
        return jsonify({"ok": False,
                        "error": "没找到示例图：把图片放进 samples/ 文件夹，或直接上传自己的图"}), 200
    img = cv2.imdecode(np.fromfile(SAMPLE, np.uint8), cv2.IMREAD_COLOR)
    body = request.get_json(silent=True) or {}
    try:
        clear = float(body.get("clear", 6))
    except (TypeError, ValueError):
        clear = 6.0
    edge = body.get("edge", "keep")
    if edge not in ("keep", "drop"):
        edge = "keep"
    return _run(img, clear, uuid.uuid4().hex[:8], edge)


@app.errorhandler(413)
def too_large(_):
    return jsonify({"ok": False, "error": "文件超过 40MB"}), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f" * dish-crop studio -> http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
