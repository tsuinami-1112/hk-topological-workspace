#!/usr/bin/env python3
"""Synthetic equirectangular view from the home balcony, for matching against photos and video.

Every pixel is one azimuth / elevation-angle direction; it shows the first surface hit along that
ray: water, terrain, tree canopy or a building, shaded by distance, with estate and peak labels and
a bearing scale. Garden Vista Block B (the observer's own block) is left out.

Usage: python analyses/balcony_render.py --az0 200 --az1 60 --el0 -22 --el1 14 --out out/balcony_render.png
       (--e/--n/--h/--exclude render from another viewpoint; --meta writes the skyline that
        analyses/balcony_video.py and tools/camcal.py calibrate photos against)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import hkgeo  # noqa: E402
from tools.dsm import building_tops  # noqa: E402

R_EFF = 6371000.0 * 4 / 3
HOME_BLOCK = "Garden Vista Block B"


def estate(name):
    return re.sub(r"\s+(tower|block|blk|house)\s*[\w']+$", "", name, flags=re.I) if isinstance(name, str) else None


def main(argv=None):
    from PIL import Image, ImageDraw, ImageFont
    from rasterio.features import rasterize
    from scipy.ndimage import map_coordinates

    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default=str(ROOT / "out" / "nodes.geojson"))
    ap.add_argument("--az0", type=float, default=200.0)
    ap.add_argument("--az1", type=float, default=60.0, help="end azimuth; may be < az0 (wraps through north)")
    ap.add_argument("--el0", type=float, default=-22.0)
    ap.add_argument("--el1", type=float, default=14.0)
    ap.add_argument("--res", type=float, default=0.04, help="degrees per pixel")
    ap.add_argument("--rmax", type=float, default=16000.0)
    ap.add_argument("--h", type=float, default=None, help="observer height mPD (default: registry antenna)")
    ap.add_argument("--e", type=float, default=None, help="observer easting, HK1980 (default: registry home antenna)")
    ap.add_argument("--n", type=float, default=None, help="observer northing, HK1980 (default: registry home antenna)")
    ap.add_argument("--exclude", default=HOME_BLOCK, help="LandsD building name left out of the model (the observer's own)")
    ap.add_argument("--out", default=str(ROOT / "out" / "balcony_render.png"))
    ap.add_argument("--meta", default=None, help="write per-column info (az, skyline, labels) as JSON")
    a = ap.parse_args(argv)

    reg = json.loads(Path(a.registry).read_text())
    home = next(f["properties"] for f in reg["features"] if "home" in f["properties"]["roles"])
    ant = next(x for x in home["antennas"] if x["band"] == "lora")
    e0 = a.e if a.e is not None else home["hk80"]["e"]
    n0 = a.n if a.n is not None else home["hk80"]["n"]
    h0 = a.h if a.h is not None else ant["mpd"]
    az1 = a.az1 + 360 if a.az1 <= a.az0 else a.az1
    az = np.arange(a.az0, az1, a.res)
    el = np.arange(a.el1, a.el0, -a.res)                    # top row first

    B = (e0 - a.rmax - 50, n0 - a.rmax - 50, e0 + a.rmax + 50, n0 + a.rmax + 50)
    dtm, tr = hkgeo.load_dem(B)
    _, cmean, _ = hkgeo.load_canopy(B)
    bld = building_tops(B)
    bld = bld[bld["BuildingNameEN"].fillna("").str.lower() != (a.exclude or "").lower()].sort_values("top_mpd").reset_index(drop=True)
    tops = rasterize(((g, float(h)) for g, h in zip(bld.geometry, bld["top_mpd"])), out_shape=dtm.shape, transform=tr,
                     fill=np.nan, dtype="float32")
    bid = rasterize(((g, i) for i, g in enumerate(bld.geometry)), out_shape=dtm.shape, transform=tr, fill=-1, dtype="int32")
    water = ~np.isfinite(dtm) | (dtm <= 1.0)
    ground = np.where(np.isfinite(dtm), np.maximum(dtm, 0.0), 0.0)
    canopy = ground + np.nan_to_num(cmean, nan=0.0)
    surf = np.fmax(canopy, np.nan_to_num(tops, nan=-1e9)).astype("float32")
    kind = np.where(np.isfinite(tops) & (np.nan_to_num(tops, nan=-1e9) >= canopy - 0.3), 3,
                    np.where(np.nan_to_num(cmean, nan=0) > 2.0, 2, np.where(water, 0, 1))).astype("int8")

    # ray samples: denser near the observer
    s = np.concatenate([np.arange(2.0, 400.0, 1.0), np.arange(400.0, 3000.0, 2.5), np.arange(3000.0, a.rmax, 6.0)])
    img = np.zeros((len(el), len(az), 3), np.float32)
    sky = np.zeros(len(az))
    col_src = []
    tanel = np.tan(np.radians(el))
    for j, A in enumerate(az):
        r = np.radians(A)
        pe, pn = e0 + np.sin(r) * s, n0 + np.cos(r) * s
        c = (pe - tr.c) / tr.a - 0.5
        rw = (pn - tr.f) / tr.e - 0.5
        ci, ri = np.clip(np.round(c).astype(int), 0, dtm.shape[1] - 1), np.clip(np.round(rw).astype(int), 0, dtm.shape[0] - 1)
        z = surf[ri, ci]
        g = (z - h0) / s - s / (2 * R_EFF)                    # tangent of the elevation angle
        gm = np.maximum.accumulate(g)
        sky[j] = np.degrees(np.arctan(gm[-1]))
        # first sample whose angle reaches each row's angle
        k = np.searchsorted(gm, tanel, side="left")
        hit = k < len(s)
        kk = np.minimum(k, len(s) - 1)
        d = s[kk]
        kd = kind[ri[kk], ci[kk]]
        fog = np.clip(np.log10(np.maximum(d, 20)) - 1.3, 0, 3) / 3.0      # 0 near .. 1 far
        base = np.where(kd[:, None] == 3, [[0.42, 0.45, 0.50]],
                np.where(kd[:, None] == 2, [[0.25, 0.42, 0.25]],
                np.where(kd[:, None] == 1, [[0.52, 0.48, 0.38]], [[0.36, 0.50, 0.62]])))
        colr = base * (1 - fog[:, None]) + np.array([0.80, 0.83, 0.88]) * fog[:, None] * 0.85
        colr = np.where(hit[:, None], colr, [[0.97, 0.97, 0.99]])
        img[:, j, :] = colr
        # skyline source for labels
        kmax = int(np.argmax(g))
        b = bid[ri[kmax], ci[kmax]]
        col_src.append((int(b) if kind[ri[kmax], ci[kmax]] == 3 else -1, float(s[kmax]), float(pe[kmax]), float(pn[kmax])))

    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    W, H = im.size
    pad_top = 90
    canvas = Image.new("RGB", (W, H + pad_top + 40), (255, 255, 255))
    canvas.paste(im, (0, pad_top))
    dr = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 13)
        small = ImageFont.truetype("DejaVuSans.ttf", 11)
    except OSError:
        font = small = ImageFont.load_default()

    def y_of(e):
        return pad_top + (a.el1 - e) / a.res

    # bearing ticks every 5 deg, labels every 10
    for t in np.arange(np.ceil(a.az0 / 5) * 5, az1, 5):
        x = (t - a.az0) / a.res
        dr.line([(x, pad_top + H), (x, pad_top + H + (10 if t % 10 == 0 else 5))], fill=(0, 0, 0))
        if t % 10 == 0:
            dr.text((x - 12, pad_top + H + 12), f"{int(t % 360)}°", fill=(0, 0, 0), font=font)
    # horizon line
    y0 = y_of(0)
    dr.line([(0, y0), (W, y0)], fill=(200, 60, 60))

    # labels: estates and peaks forming the skyline
    peaks = hkgeo.load_vector("osm", B, layer="peaks", pad=0)
    pnm = [x if isinstance(x, str) else (y if isinstance(y, str) else None) for x, y in zip(peaks["name:en"], peaks["name"])]
    pxy = np.column_stack([peaks.geometry.x, peaks.geometry.y])
    runs, i = [], 0
    while i < len(az):
        key = estate(bld.iloc[col_src[i][0]]["BuildingNameEN"]) if col_src[i][0] >= 0 else None
        j = i
        while j + 1 < len(az):
            k2 = estate(bld.iloc[col_src[j + 1][0]]["BuildingNameEN"]) if col_src[j + 1][0] >= 0 else None
            if k2 != key or (key is None and abs(col_src[j + 1][1] - col_src[j][1]) > 300):
                break
            j += 1
        m = i + int(np.argmax(sky[i:j + 1]))
        if key:
            runs.append((m, key, col_src[m][1]))
        else:
            ex, ny = col_src[m][2], col_src[m][3]
            dd = np.hypot(pxy[:, 0] - ex, pxy[:, 1] - ny)
            for q in np.argsort(dd)[:4]:
                if dd[q] > 350:
                    break
                if pnm[q] and not any("一" <= ch <= "鿿" for ch in pnm[q]):
                    runs.append((m, pnm[q], col_src[m][1]))
                    break
        i = j + 1
    best = {}
    for m, name, d in runs:
        if name not in best or sky[m] > sky[best[name][0]]:
            best[name] = (m, d)
    placed = []
    for name, (m, d) in sorted(best.items(), key=lambda kv: kv[1][0]):
        x = m
        text = f"{name} {d / 1000:.1f}km"
        wtxt = dr.textlength(text, font=small)
        lv = 0
        while any(abs(x - px) < (wtxt + pw) / 2 + 4 for px, pw, pl in placed if pl == lv):
            lv += 1
        placed.append((x, wtxt, lv))
        ty = 4 + (lv % 6) * 14
        dr.line([(x, ty + 12), (x, y_of(sky[m]))], fill=(150, 150, 150))
        dr.text((x - wtxt / 2, ty), text, fill=(20, 40, 70), font=small)
    canvas.save(a.out)
    if a.meta:
        Path(a.meta).write_text(json.dumps({"az0": a.az0, "res": a.res, "el1": a.el1, "pad_top": pad_top, "h0": h0,
                                            "e0": e0, "n0": n0, "sky": [round(float(v), 3) for v in sky],
                                            "labels": {k: [float(az[v[0]] % 360), round(float(sky[v[0]]), 2), round(v[1])]
                                                       for k, v in best.items()}}))
    print("saved", a.out, canvas.size, "| labels:", len(best))


if __name__ == "__main__":
    main()
