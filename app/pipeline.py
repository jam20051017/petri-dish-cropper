#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""培养皿去壁裁切 — 核心算法（可被 CLI / Web 复用）

切口形状：沿皿壁内缘用稳健低阶傅里叶级数（r(θ) 的 0–4 阶谐波，最小二乘 + Tukey
迭代重加权）拟合出光滑闭合曲线 —— 允许培养皿有轻微形变（椭圆 / 略不规则），
不强制正圆；但级数截断保证边界 C∞ 光滑、没有手绘般的抖动，再沿径向内缩
`clear` 像素作为与皿壁的恒定间隙。
"""
import math

import cv2
import numpy as np

SMOOTH_K = 4          # 傅里叶最高阶数（越大越能贴形变，也越容易起波纹；4 已够椭圆/三瓣等形变）
SMOOTH_NA = 720       # 曲线采样点数
AA_SUPER = 4          # 抗锯齿超采样倍数


def _polar(imgf, cx, cy, angles, radii):
    X = cx + np.cos(angles)[:, None] * radii[None, :]
    Y = cy + np.sin(angles)[:, None] * radii[None, :]
    return cv2.remap(imgf, X.astype(np.float32), Y.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _median_ang(M, k=31):
    pad = k // 2
    Mp = np.concatenate([M[-pad:], M, M[:pad]], axis=0)
    return np.median(np.lib.stride_tricks.sliding_window_view(Mp, k, axis=0), axis=2)


def find_dish(gray, na=1440, lo=None, hi=None, step=0.5, hint=None):
    """沿射线找皿壁内缘（最大负梯度）→ 圆拟合求圆心。返回 cx, cy, r(θ), angles, Rfit

    搜索半径带随图像尺寸自适应（lo/hi 为 None 时），避免小图（如 1000px 缩略图）
    的壁内缘落在固定带之外导致把细胞/反光误当皿壁。"""
    H, W = gray.shape
    if lo is None:
        lo = 0.30 * min(H, W)
    if hi is None:
        hi = min(0.80 * min(H, W), max(H, W) * 0.62)
    angles = np.arange(na) * 2 * np.pi / na
    radii = np.arange(lo, hi, step)
    band = (radii[:-1] > lo + (radii[-1] - lo) * 0.22) & (radii[:-1] < radii[-1] - (radii[-1] - lo) * 0.16)

    def curve(cx, cy):
        P = _median_ang(_polar(gray, cx, cy, angles, radii), 41)
        d = np.diff(P, axis=1)
        return _median_ang(radii[:-1][band][np.argmin(d[:, band], axis=1)][:, None], 9)[:, 0]

    cx, cy = (W / 2, H / 2) if hint is None else hint
    best = None
    for _ in range(6):
        rc = curve(cx, cy)
        X, Y = cx + rc * np.cos(angles), cy + rc * np.sin(angles)
        A = np.c_[2 * X, 2 * Y, np.ones(len(X))]
        b = X ** 2 + Y ** 2
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        ncx, ncy = float(sol[0]), float(sol[1])
        R = np.sqrt(sol[2] + ncx ** 2 + ncy ** 2)
        resid = np.hypot(X - ncx, Y - ncy) - R
        keep = np.abs(resid) < max(4.0, np.percentile(np.abs(resid), 90))
        sol, *_ = np.linalg.lstsq(A[keep], b[keep], rcond=None)
        cx, cy = float(sol[0]), float(sol[1])
        best = (cx, cy, R)
    rc = curve(cx, cy)
    return cx, cy, rc, angles, best[2]


# ---------------------------------------------------------------- 光滑曲线拟合

def _fourier_basis(ang, K=SMOOTH_K):
    cols = [np.ones(len(ang))]
    for k in range(1, K + 1):
        cols += [np.cos(k * ang), np.sin(k * ang)]
    return np.stack(cols, 1)


def fit_smooth_radius(ang, r, K=SMOOTH_K, iters=12):
    """稳健低阶傅里叶拟合 r(θ)=a0+Σ[a_k cos kθ + b_k sin kθ]。

    贴壁细胞 / 反光会让个别角度的壁曲线离群，Tukey 迭代重加权把离群点权重压到 0，
    级数本身只有 2K+1 个系数、角度连续，所以拟合结果必定光滑，且能容纳低频形变。
    返回 coef, rf, inl, rms。"""
    A = _fourier_basis(ang, K)
    w = np.ones(len(r))
    coef = None
    for _ in range(iters):
        coef, *_ = np.linalg.lstsq(A * w[:, None], r * w, rcond=None)
        res = r - A @ coef
        s = 1.4826 * np.median(np.abs(res - np.median(res))) + 1e-6
        u = res / (4.685 * s)
        w = np.where(np.abs(u) < 1.0, (1.0 - u ** 2) ** 2, 1e-3)
    rf = A @ coef
    res = r - rf
    s = 1.4826 * np.median(np.abs(res - np.median(res))) + 1e-6
    inl = np.abs(res) <= max(3.0, 4.685 * s)
    rms = float(res[inl].std()) if int(inl.sum()) > 12 else float("nan")
    return coef, rf, inl, rms


def _edge_radius(c, s, cx, cy, H, W):
    """从 (cx,cy) 沿方向 (c,s) 到图像边界的距离（像素中心坐标 0..W-1 / 0..H-1）"""
    c = np.asarray(c, np.float64)
    s = np.asarray(s, np.float64)
    tx = np.full(c.shape, np.inf)
    pos, neg = c > 1e-9, c < -1e-9
    tx[pos] = (W - 1 - cx) / c[pos]
    tx[neg] = (0 - cx) / c[neg]
    ty = np.full(s.shape, np.inf)
    pos, neg = s > 1e-9, s < -1e-9
    ty[pos] = (H - 1 - cy) / s[pos]
    ty[neg] = (0 - cy) / s[neg]
    return np.minimum(tx, ty)


def _curve_mask(poly, H, W, S=AA_SUPER):
    """由闭合折线生成二值掩膜（含抗锯齿阈值）与 S× 超采样抗锯齿掩膜。返回 mask, mask_aa, bbox"""
    x0 = max(0, int(np.floor(poly[:, 0].min())))
    y0 = max(0, int(np.floor(poly[:, 1].min())))
    x1 = min(W, int(np.ceil(poly[:, 0].max())) + 1)
    y1 = min(H, int(np.ceil(poly[:, 1].max())) + 1)
    w_, h_ = max(1, x1 - x0), max(1, y1 - y0)
    big = np.zeros((h_ * S, w_ * S), np.uint8)
    p = np.round((poly - np.array([x0, y0], np.float32)) * S).astype(np.int32)
    cv2.fillPoly(big, [p], 255)
    aa = np.zeros((H, W), np.uint8)
    aa[y0:y1, x0:x1] = cv2.resize(big, (w_, h_), interpolation=cv2.INTER_AREA)
    mask = (aa >= 128).astype(np.uint8) * 255
    return mask, aa, [x0, y0, w_, h_]


def _finalize(img, mask, mask_aa, bbox, poly, center, clear, edge,
              thr=None, base_r=None, deform=0.0, inlier=1.0, wall_r=None, note=None):
    """公共收尾：贴边细胞处理 + 白底/透明/叠图 + 指标 + 告警。"""
    H, W = img.shape[:2]
    x0, y0, w_, h_ = bbox
    cx, cy = center
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b, _, r_ = [c.astype(np.float32) for c in cv2.split(img)]
    br = b - r_
    cellish = ((br > 40) & (gray < 190)).astype(np.uint8)
    cm = cv2.morphologyEx(cellish, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # 跨在切口曲线上的细胞：默认保留（只裁掉曲线外那部分），可选整块剔除
    n2, lb, s2, c2 = cv2.connectedComponentsWithStats(cm, 8)
    dc = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    rm = np.zeros((H, W), np.uint8)
    dropped, clipped = [], []
    for i in range(1, n2):
        if s2[i, cv2.CC_STAT_AREA] < 8:
            continue
        d = dc[lb == i]
        if (d == 0).any() and (d > 0).any():
            item = [int(c2[i][0]), int(c2[i][1]), int(s2[i, cv2.CC_STAT_AREA])]
            clipped.append(item)
            if edge == "drop":
                rm[lb == i] = 255
                dropped.append(item)
    if edge == "drop" and rm.any():
        clean = cv2.inpaint(img, cv2.dilate(rm, np.ones((5, 5), np.uint8)), 4, cv2.INPAINT_TELEA)
    else:
        clean = img

    al = (mask_aa.astype(np.float32) / 255.0)[..., None]
    white = (clean.astype(np.float32) * al + 255.0 * (1 - al)).astype(np.uint8)[y0:y0 + h_, x0:x0 + w_]
    rgba = cv2.cvtColor(clean, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = mask_aa
    rgba = rgba[y0:y0 + h_, x0:x0 + w_]

    # ---- 指标 ----
    gd = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype(np.float32)
    d_in = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    celld = cv2.dilate(cm, np.ones((9, 9), np.uint8)).astype(bool)
    border = (d_in > 0) & (d_in <= 13) & (~celld)      # 切口内侧 13px 带
    near = (d_in > 13) & (d_in <= 45) & (~celld)       # 紧邻的内侧参照
    deep = (d_in > 60) & (~celld)
    bmed = float(np.median(gd[border])) if border.sum() > 50 else float("nan")
    nmed = float(np.median(gd[near])) if near.sum() > 50 else float("nan")
    imed = float(np.median(gd[deep])) if deep.sum() > 50 else float("nan")

    # 圆弧检测：残留皿壁会形成一段比邻域更暗的弧，渐晕不会
    ys, xs = np.mgrid[0:H, 0:W]
    ang_bin = ((np.arctan2(ys - cy, xs - cx) % (2 * np.pi)) / (2 * np.pi) * 360).astype(int) % 360
    bin_med = np.full(360, np.nan)
    for k in range(360):
        sel = border & (ang_bin == k)
        if sel.sum() > 30:
            bin_med[k] = np.median(gd[sel])
    ok_bins = np.isfinite(bin_med)
    dark_frac = float(np.mean(bin_med[ok_bins] < nmed - 8)) if ok_bins.sum() > 20 else 0.0
    warn = None
    if dark_frac > 0.25 or (bmed - nmed) < -6:
        warn = ("切口内侧仍有一段偏暗的弧线（可能是皿壁很淡或打光不均），"
                "把间隙调大 3–6px 再跑一次会更稳")

    area = float((mask_aa.astype(np.float32) / 255.0).sum())
    dia_eq = 2.0 * math.sqrt(max(area, 0.0) / math.pi) if area > 0 else 0.0
    overlay = img.copy()
    cv2.polylines(overlay, [np.round(poly).astype(np.int32)], True, (0, 190, 0),
                  max(2, W // 420), cv2.LINE_AA)

    m = {"border_gray": bmed, "interior_gray": imed, "near_gray": nmed,
         "delta": bmed - nmed, "dark_frac": dark_frac,
         "rim_like_px": int((border & (gd < thr) & (br > 14)).sum()) if thr is not None else 0,
         "size": [int(w_), int(h_)],
         "diameter": int(round(dia_eq)),
         "deform_px": round(float(deform), 1),
         "wall_inlier": round(float(inlier), 2),
         "area_ratio": float((mask > 0).sum() / (np.pi * base_r ** 2)) if base_r else 0.0,
         "clear_ask": float(clear),
         "threshold": round(float(thr), 1) if thr is not None else 0.0}
    res = {"ok": True, "white": white, "rgba": rgba, "overlay": overlay, "poly": poly,
           "bbox": [int(x0), int(y0), int(w_), int(h_)],
           "center": [float(cx), float(cy)],
           "wall_r": wall_r if wall_r is not None else [0.0, 0.0],
           "dropped": dropped, "clipped": len(clipped), "edge": edge,
           "metrics": m, "warn": warn}
    if note:
        res["note"] = note
    return res


def process(img, clear=6.0, keep_scale=1.0, edge="keep"):
    """img: BGR uint8。返回白底图 / 透明图 / 叠加图 / 指标。

    切口：稳健傅里叶光滑闭合曲线（可跟形变，不强制正圆），沿径向内缩 clear 像素。
    clear: 与皿壁的间隙（px）；edge: keep=保留被切口穿过的细胞，drop=整块剔除。"""
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b, _, r_ = [c.astype(np.float32) for c in cv2.split(img)]
    br = b - r_

    cx, cy, rc, angles, Rfit = find_dish(gray)
    if not np.isfinite(rc).all():
        return _precropped(img, clear, "未找到皿壁，按已裁切图处理", edge)

    # ---- 沿皿壁内缘拟合光滑闭合曲线（代替原来的最大内切正圆）----
    coef, rf, inl, rms = fit_smooth_radius(angles, rc)
    rmean = float(np.mean(rf))
    rspan = float(rf.max() - rf.min())
    if (not np.isfinite(rf).all() or inl.mean() < 0.55 or rspan > rmean * 0.28
            or not np.isfinite(rms) or rms > max(4.0, 0.02 * rmean)):
        return _precropped(img, clear,
                           f"皿壁检测不稳定（半径波动 {rspan:.0f}px，内点 {inl.mean() * 100:.0f}%），按已裁切图处理", edge)
    deform = rspan / 2.0

    # 自适应阈值：只作为参考指标（残留像素/对照），不再决定切口位置
    ys, xs = np.mgrid[0:H, 0:W]
    rr = np.hypot(xs - cx, ys - cy)
    I = float(np.median(gray[rr < 0.6 * rmean]))
    rim_vals = []
    for off in (12.0, 18.0):
        for a in range(0, 360, 2):
            t = np.radians(a)
            rad = float(np.interp(t, angles, rc)) + off
            x, y = cx + rad * np.cos(t), cy + rad * np.sin(t)
            if 0 <= x < W and 0 <= y < H:
                rim_vals.append(float(gray[int(y), int(x)]))
    G = float(np.median(rim_vals)) if rim_vals else I - 30.0
    if G > I - 6:
        G = I - 30.0
    thr = float(np.clip(I - 0.20 * (I - G), I - 32.0, I - 5.0))

    # ---- 求曲线：光滑半径 − 间隙，整体保证落在图像内 ----
    ang2 = np.arange(SMOOTH_NA) * 2 * np.pi / SMOOTH_NA
    r_sm = _fourier_basis(ang2) @ coef
    r_fin = r_sm - float(clear)
    ca, sa = np.cos(ang2), np.sin(ang2)
    r_lim = _edge_radius(ca, sa, cx, cy, H, W) - 1.5
    over = float(np.max(r_fin - r_lim))
    if over > 0:
        r_fin = r_fin - over                  # 均匀内缩：形状与光滑度都不变
    if float(r_fin.min()) < 12.0:
        return {"ok": False, "error": "间隙过大，裁切区域已退化，请调小间隙"}
    poly = np.stack([cx + r_fin * ca, cy + r_fin * sa], 1).astype(np.float32)

    mask, mask_aa, bbox = _curve_mask(poly, H, W)
    if int((mask > 0).sum()) < H * W * 0.01:
        return {"ok": False, "error": "皿内可用区域过小，把间隙调小一些再试"}

    return _finalize(img, mask, mask_aa, bbox, poly, (cx, cy), clear, edge,
                     thr=thr, base_r=Rfit, deform=deform, inlier=float(inl.mean()),
                     wall_r=[float(rc.min()), float(rc.max())])


def _precropped(img, clear=6.0, note="", edge="keep"):
    """兜底：图已裁到培养区（看不到玻璃壁）→ 对培养区外轮廓做稳健傅里叶光滑拟合，
    沿轮廓内缩一圈抗锯齿边。轮廓允许轻微形变，但要求光滑、且必须是白底留边的已裁图。"""
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

    fg = (gray <= 244).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg, 8)
    if n < 2:
        return {"ok": False, "error": "未找到培养区（整图接近纯白）"}
    idx = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[idx, cv2.CC_STAT_AREA] < H * W * 0.12:
        return {"ok": False, "error": "培养区占比过小，检测失败"}
    m = (lab == idx).astype(np.uint8)

    ys, xs = np.nonzero(m)
    cx, cy = float(xs.mean()), float(ys.mean())

    na = SMOOTH_NA
    ang = np.arange(na) * 2 * np.pi / na
    step = 0.5
    radii = np.arange(step, float(np.hypot(H, W)), step)
    X = cx + np.cos(ang)[:, None] * radii[None, :]
    Y = cy + np.sin(ang)[:, None] * radii[None, :]
    vals = cv2.remap(m * 255, X.astype(np.float32), Y.astype(np.float32),
                     cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    eb = _edge_radius(np.cos(ang), np.sin(ang), cx, cy, H, W)
    rb = np.zeros(na, np.float32)
    for i in range(na):
        ok = np.nonzero(vals[i] > 0)[0]
        if len(ok):
            rb[i] = radii[ok[-1]] + step * 0.5
    # 未裁切的整图（前景铺满四周）不是"已裁到培养区"的图，不能拿图像边框当培养区边界
    if float(np.mean(rb >= eb - 1.5)) > 0.5:
        return {"ok": False, "error": "未找到培养区边界（图片四周没有留白），无法定位可裁切区域"}

    coef, rf, inl, rms = fit_smooth_radius(ang, rb)
    rmean = float(np.mean(rf))
    span = float(rf.max() - rf.min())
    if (not np.isfinite(rf).all() or rmean < 30 or inl.mean() < 0.60
            or span > rmean * 0.30 or not np.isfinite(rms) or rms > max(2.5, 0.012 * rmean)):
        return {"ok": False, "error": "培养区轮廓不规整，无法拟合光滑边界"}

    # 已裁图没有玻璃壁，只需收掉边界一圈抗锯齿边
    inset = max(3.0, min(8.0, clear * 0.35))
    r_fin = rf - inset
    cb, sb = np.cos(ang), np.sin(ang)
    r_lim = eb - 1.5
    over = float(np.max(r_fin - r_lim))
    if over > 0:
        r_fin = r_fin - over
    if float(r_fin.min()) < 12.0:
        return {"ok": False, "error": "可用区域过小"}
    poly = np.stack([cx + r_fin * cb, cy + r_fin * sb], 1).astype(np.float32)

    mask, mask_aa, bbox = _curve_mask(poly, H, W)
    if int((mask > 0).sum()) < H * W * 0.01:
        return {"ok": False, "error": "可用区域过小"}

    thr = float(np.median(gray[ys[np.hypot(xs - cx, ys - cy) < 0.6 * rmean],
                                xs[np.hypot(xs - cx, ys - cy) < 0.6 * rmean]]) - 20.0)
    return _finalize(img, mask, mask_aa, bbox, poly, (cx, cy), clear, edge,
                     thr=thr, base_r=rmean, deform=span / 2.0, inlier=float(inl.mean()),
                     wall_r=[round(rmean, 1), round(rmean, 1)], note=note)


def zoom_strip(img, res, n=4, hw=90):
    """4 组边缘前后对比小图"""
    cx, cy = res["center"]
    poly = res["poly"]
    rmean = float(np.hypot(poly[:, 0] - cx, poly[:, 1] - cy).mean())
    H, W = img.shape[:2]
    white = res["white"]
    bx, by, bw, bh = res["bbox"]
    canvas = np.full((H, W, 3), 255, np.uint8)
    y1 = min(H, by + bh); x1 = min(W, bx + bw)
    canvas[by:y1, bx:x1] = white[:y1 - by, :x1 - bx]
    cols = []
    for deg in (28, 145, 205, 300):
        a = np.radians(deg)
        px, py = cx + rmean * np.cos(a), cy + rmean * np.sin(a)
        ox = int(np.clip(px - hw, 0, W - 2 * hw)); oy = int(np.clip(py - hw, 0, H - 2 * hw))
        bef = img[oy:oy + 2 * hw, ox:ox + 2 * hw].copy()
        cv2.polylines(bef, [(poly - [ox, oy]).astype(np.int32)], True, (0, 210, 0), 2, cv2.LINE_AA)
        aft = canvas[oy:oy + 2 * hw, ox:ox + 2 * hw].copy()
        bef = cv2.resize(bef, (260, 260), interpolation=cv2.INTER_CUBIC)
        aft = cv2.resize(aft, (260, 260), interpolation=cv2.INTER_CUBIC)
        l1 = np.full((26, 260, 3), 255, np.uint8)
        cv2.putText(l1, "BEFORE", (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (70, 70, 70), 1, cv2.LINE_AA)
        l2 = np.full((26, 260, 3), 255, np.uint8)
        cv2.putText(l2, "AFTER", (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 110, 30), 1, cv2.LINE_AA)
        col = np.vstack([l1, bef, l2, aft])
        cv2.rectangle(col, (0, 0), (259, col.shape[0] - 1), (215, 215, 215), 1)
        cols.append(col)
    return np.hstack(cols)
