#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""批量去壁裁切 —— 不需要常驻服务的离线版

用法:
    python batch.py "D:\\1\\AI训练-克隆截图"
    python batch.py 图目录 -o 输出目录 --clear 13 --recursive

切口形状：沿皿壁内缘拟合光滑闭合曲线（允许培养皿轻微形变，不强制正圆），
沿曲线内缩恒定间隙 clear。

产出（默认写到 <图目录>/cropped_circle/）:
    <原名>_white.png        白底成品（光滑闭合边界）
    <原名>_transparent.png  透明底成品
    <原名>_compare.jpg      左原图(绿线) / 右成品 对照
    report.html             汇总报告，双击即可用浏览器打开（无需服务器）
    summary.csv             指标汇总
"""
import argparse
import csv
import html
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pipeline  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def imread_u(p):
    """支持中文路径"""
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def write_u(p, im, quality=None):
    ext = os.path.splitext(p)[1].lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, quality or 94] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, im, params)
    if not ok:
        raise RuntimeError("编码失败: " + p)
    with open(p, "wb") as f:
        f.write(buf.tobytes())


def _fit_h(im, h):
    f = h / im.shape[0]
    return cv2.resize(im, (max(1, int(im.shape[1] * f)), h), interpolation=cv2.INTER_AREA)


def compare_pair(img, res, out_path, h=520):
    """左：原图 + 绿线（切口曲线）；右：光滑曲线成品"""
    H, W = img.shape[:2]
    left = img.copy()
    cv2.polylines(left, [res["poly"].astype(np.int32)], True, (0, 190, 0),
                  max(2, W // 420), cv2.LINE_AA)
    white = res["white"]
    side = max(W, H)
    right = np.full((side, side, 3), 255, np.uint8)
    oy, ox = (side - white.shape[0]) // 2, (side - white.shape[1]) // 2
    right[oy:oy + white.shape[0], ox:ox + white.shape[1]] = white

    l, r = _fit_h(left, h), _fit_h(right, h)
    gap = np.full((h, 12, 3), 255, np.uint8)
    write_u(out_path, np.hstack([l, gap, r]), 90)


def collect(src, recursive):
    if os.path.isfile(src):
        return [src]
    out = []
    if recursive:
        for root, _d, files in os.walk(src):
            for fn in sorted(files):
                if fn.lower().endswith(EXTS):
                    out.append(os.path.join(root, fn))
    else:
        for fn in sorted(os.listdir(src)):
            p = os.path.join(src, fn)
            if os.path.isfile(p) and fn.lower().endswith(EXTS):
                out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="图目录或单张图")
    ap.add_argument("-o", "--out", default=None, help="输出目录")
    ap.add_argument("--clear", type=float, default=6.0, help="与皿壁的间隙(px)，越小留的细胞越多")
    ap.add_argument("--edge", choices=("keep", "drop"), default="keep",
                    help="keep=保留被切口穿过的细胞(默认)  drop=整块剔除")
    ap.add_argument("--recursive", action="store_true", help="递归子目录")
    args = ap.parse_args()

    src = os.path.abspath(args.src)
    if not os.path.exists(src):
        sys.exit("路径不存在: " + src)
    out_dir = os.path.abspath(args.out or os.path.join(
        src if os.path.isdir(src) else os.path.dirname(src), "cropped_circle"))
    os.makedirs(out_dir, exist_ok=True)

    files = collect(src, args.recursive)
    if not files:
        sys.exit("没找到图片（支持 " + " ".join(EXTS) + "）")

    rows, t0 = [], time.time()
    print(f"共 {len(files)} 张，间隙 {args.clear}px，输出到 {out_dir}\n")

    for i, p in enumerate(files, 1):
        name = os.path.splitext(os.path.basename(p))[0]
        tag = f"[{i}/{len(files)}] {name}"
        img = imread_u(p)
        if img is None:
            print(f"{tag}  跳过（无法解码）")
            rows.append(dict(name=name, ok=False, note="无法解码"))
            continue
        r = pipeline.process(img, clear=args.clear, edge=args.edge)
        if not r.get("ok"):
            print(f"{tag}  失败：{r.get('error')}")
            rows.append(dict(name=name, ok=False, note=r.get("error", "处理失败")))
            continue

        fw = os.path.join(out_dir, name + "_white.png")
        ft = os.path.join(out_dir, name + "_transparent.png")
        fc = os.path.join(out_dir, name + "_compare.jpg")
        write_u(fw, r["white"])
        write_u(ft, r["rgba"])
        compare_pair(img, r, fc)

        m = r["metrics"]
        rows.append(dict(
            name=name, ok=True, note="", diameter=m["diameter"],
            deform=m.get("deform_px", 0.0),
            center=f"{r['center'][0]:.0f},{r['center'][1]:.0f}",
            border=m["border_gray"], inner=m["interior_gray"], delta=m["delta"],
            dark=m.get("dark_frac", 0.0), dropped=len(r["dropped"]),
            clipped=r.get("clipped", 0),
            warn=r.get("warn") or "", white=fw, trans=ft, cmp=fc,
        ))
        flag = "  ⚠ " + r["warn"] if r.get("warn") else ""
        print(f"{tag}  ⌀{m['diameter']}  形变±{m.get('deform_px', 0):.1f}px  delta {m['delta']:+.1f}  "
              f"边缘{len(r['dropped'])}剔除/{r.get('clipped', 0)}切到{flag}")

    ok_rows = [r for r in rows if r["ok"]]
    bad_rows = [r for r in rows if not r["ok"]]
    warned = [r for r in ok_rows if r["warn"]]

    # ---- summary.csv ----
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["文件", "状态", "等效直径px", "形变px", "中心", "边界带灰度", "皿内灰度",
                    "灰度差", "圆弧残留比例", "边缘切到", "其中剔除", "告警"])
        for r in rows:
            if r["ok"]:
                w.writerow([r["name"], "ok", r["diameter"], f"{r['deform']:.1f}", r["center"],
                            f"{r['border']:.1f}", f"{r['inner']:.1f}",
                            f"{r['delta']:+.1f}", f"{r['dark']:.3f}",
                            r["clipped"], r["dropped"], r["warn"]])
            else:
                w.writerow([r["name"], "失败", "", "", "", "", "", "", "", "", "", r["note"]])

    # ---- report.html（file:// 可直接打开）----
    def esc(s):
        return html.escape(str(s))

    cards = []
    for r in rows:
        if not r["ok"]:
            cards.append(f"""<div class="card bad"><h3>{esc(r['name'])}</h3>
<p class="err">处理失败：{esc(r['note'])}</p></div>""")
            continue
        cmp_rel = os.path.relpath(r["cmp"], out_dir).replace("\\", "/")
        white_rel = os.path.relpath(r["white"], out_dir).replace("\\", "/")
        trans_rel = os.path.relpath(r["trans"], out_dir).replace("\\", "/")
        cls = "card warn" if r["warn"] else "card"
        warn_html = f'<p class="warnmsg">⚠ {esc(r["warn"])}</p>' if r["warn"] else ""
        cards.append(f"""<div class="{cls}">
  <h3>{esc(r['name'])} <span class="dia">⌀ {r['diameter']}px · 形变 ±{r['deform']:.1f}px</span></h3>
  <a href="{esc(white_rel)}" target="_blank"><img src="{esc(cmp_rel)}" alt="{esc(r['name'])}"></a>
  <div class="metrics">
    <span>边界带灰度 <b>{r['border']:.1f}</b></span>
    <span>皿内基准 <b>{r['inner']:.1f}</b></span>
    <span class="{'ok' if abs(r['delta'])<=2 else 'ng'}">差值 <b>{r['delta']:+.1f}</b></span>
    <span>圆弧残留 <b>{r['dark']:.3f}</b></span>
    <span>边缘被切 <b>{r['clipped']}</b>（保留）</span>
  </div>
  {warn_html}
  <p class="links"><a href="{esc(white_rel)}" target="_blank">白底PNG</a>
  · <a href="{esc(trans_rel)}" target="_blank">透明PNG</a></p>
</div>""")

    total = len(rows)
    summary = (f"共 {total} 张 · 成功 {len(ok_rows)} · 失败 {len(bad_rows)} · "
               f"需注意 {len(warned)} · 耗时 {time.time()-t0:.0f}s")
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>去壁裁切报告</title>
<style>
:root{{--ink:#1b2330;--ink2:#5b6577;--ink3:#8b95a5;--line:#e3e8ef;--ok:#1a7f4b;--warn:#a86400;--bad:#b3261e}}
*{{box-sizing:border-box}}
body{{margin:0;padding:32px;font:15px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif;
color:var(--ink);background:#f6f8fb}}
h1{{font-size:22px;margin:0 0 6px}}
.sub{{color:var(--ink2);font-size:13.5px;margin:0 0 24px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(460px,1fr));gap:18px}}
.card{{background:#fff;border:1px solid var(--line);border-radius:14px;padding:16px;overflow:hidden}}
.card.warn{{border-color:#f0d9a8;background:#fffdf7}}
.card.bad{{border-color:#f6cfcb}}
.card h3{{font-size:14px;margin:0 0 10px;display:flex;justify-content:space-between;align-items:baseline}}
.dia{{color:var(--ink3);font-weight:500;font-size:13px}}
.card img{{width:100%;display:block;border:1px solid var(--line);border-radius:9px}}
.metrics{{display:flex;flex-wrap:wrap;gap:6px 16px;margin-top:11px;font-size:12.5px;color:var(--ink2)}}
.metrics b{{color:var(--ink);font-variant-numeric:tabular-nums}}
.metrics .ok b{{color:var(--ok)}} .metrics .ng b{{color:var(--bad)}}
.warnmsg{{margin:10px 0 0;font-size:12.5px;color:var(--warn);background:#fff5e6;
border:1px solid #f3dfb8;border-radius:8px;padding:8px 10px}}
.err{{color:var(--bad);font-size:13px}}
.links{{margin:10px 0 0;font-size:12.5px}}
a{{color:#2563a8;text-decoration:none}} a:hover{{text-decoration:underline}}
.foot{{margin-top:26px;color:var(--ink3);font-size:12.5px}}
</style></head><body>
<h1>去壁裁切报告（光滑闭合边界）</h1>
<p class="sub">{esc(summary)} · 间隙 {args.clear:g}px · 边缘 {("保留" if args.edge=="keep" else "剔除")} · 生成于 {time.strftime('%Y-%m-%d %H:%M')}</p>
<div class="grid">{''.join(cards)}</div>
<p class="foot">判读要点：<b>差值</b>接近 0 表示切口内侧仍是纯培养背景（无皿壁残留）；出现黄色告警说明该图间隙不足，用 --clear 调大 3–6px 重跑。</p>
</body></html>"""
    with open(os.path.join(out_dir, "report.html"), "w", encoding="utf-8") as f:
        f.write(page)

    print("\n" + "-" * 52)
    print(f"成功 {len(ok_rows)} / {total}，需注意 {len(warned)}，失败 {len(bad_rows)}")
    if warned:
        print("需要调大间隙的图：" + "、".join(r["name"] for r in warned))
    print("报告: " + os.path.join(out_dir, "report.html"))


if __name__ == "__main__":
    main()
