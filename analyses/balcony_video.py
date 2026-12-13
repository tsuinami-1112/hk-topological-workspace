#!/usr/bin/env python3
"""Measure the home balcony's clear sector from a panning phone video.

Every usable frame is calibrated against the synthetic skyline (analyses/balcony_render.py --meta),
so any pixel has a bearing; the edges of the obstructions in the video then become sector limits.
First used on the 2026-12-13 video from Garden Vista Block B (13/F): hanging AC unit on the left,
the balcony's side wall on the right.

Steps
  1. frames at 10 fps (ffmpeg), t = (k - 1) / 10 s;
  2. zoom check: SIFT similarity scale of each early frame against the first anchor. The 2026-12-13
     video opens zoomed in (2.7x) and settles by ~4 s; frames before that are not used;
  3. anchors: heading, pitch and roll per frame from the skyline, one focal length for all;
  4. other frames: their own skyline fit (obstruction columns masked) if it is good, otherwise the
     heading integrated from the nearest anchor by frame-to-frame phase correlation;
  5. obstruction edges per frame (tools.camcal.vertical_edge) -> bearings; summary = median;
  6. overlays (reference skyline, labelled landmarks, edges), a plan-view sector map, and JSON.

Usage:
  python analyses/balcony_render.py --az0 200 --az1 60 --el0 -24 --el1 14 --res 0.05 --meta out/balcony_render.json
  python analyses/balcony_video.py --video balcony.mp4 --out products/balcony/2026-12-13
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import hkgeo  # noqa: E402
from tools.camcal import (Camera, Reference, chain_headings, fit_frame, joint_focal, overlay, skyline,  # noqa: E402
                          vertical_edge, zoom_scale)

GOOD = {"med": 3.5, "inl": 0.70}          # a frame's own skyline fit is trusted above this


def frames(video, workdir, fps=10):
    out = Path(workdir) / "frames"
    if not any(out.glob("g_*.jpg")):
        out.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(video), "-vf", f"fps={fps}", "-q:v", "2",
                        str(out / "g_%04d.jpg")], check=True)
    return out


def main(argv=None):
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--render", default=str(ROOT / "out" / "balcony_render.json"))
    ap.add_argument("--registry", default=str(ROOT / "out" / "nodes.geojson"))
    ap.add_argument("--work", default=str(ROOT / "out" / "balcony_video"))
    ap.add_argument("--out", default=str(ROOT / "out" / "balcony_video"))
    ap.add_argument("--f0", type=float, default=1750.0, help="starting focal length, px")
    ap.add_argument("--anchors", type=float, nargs="+", default=[5.0, 5.5, 6.0, 6.5, 10.0, 10.5])
    ap.add_argument("--left", nargs="+", default=["3.0:368", "3.5:362", "4.0:326", "4.5:256", "5.0:148"],
                    help="frames showing the left obstruction (AC unit) as t:x, x = its right edge picked by eye "
                         "(the casing's grille defeats an automatic pick); refined to the strongest edge within 12 px")
    ap.add_argument("--right", type=float, nargs="+", default=[13.2, 13.4, 13.6, 13.8, 14.0, 14.2, 14.4, 14.6],
                    help="frames showing the right obstruction (wall)")
    ap.add_argument("--show", type=float, nargs=2, default=[4.5, 13.8], help="frames for the overlay figure")
    ap.add_argument("--marks", nargs="*", default=["Jockey Club Sha Tin Rowing Centre", "Racecourse Gardens",
                                                   "Apprentice Jockeys' School"],
                    help="LandsD building names to project into the overlays as fit checks")
    ap.add_argument("--old-sector", type=float, nargs=2, default=[232.0, 32.0], help="previous planning sector edges")
    a = ap.parse_args(argv)

    ref = Reference.from_render(a.render)
    e0, n0, h0 = ref.meta["e0"], ref.meta["n0"], ref.meta["h0"]
    fdir = frames(a.video, a.work)
    gray_cache, bgr_cache = {}, {}

    def bgr(t):
        k = int(round(t * 10)) + 1
        if k not in bgr_cache:
            bgr_cache[k] = cv2.imread(str(fdir / f"g_{k:04d}.jpg"))
        return bgr_cache[k]

    def gray(t):
        k = int(round(t * 10)) + 1
        if k not in gray_cache:
            gray_cache[k] = cv2.cvtColor(bgr(t), cv2.COLOR_BGR2GRAY)
        return gray_cache[k]

    H, W = gray(a.anchors[0]).shape
    res = {"video": Path(a.video).name, "frame_size": [W, H], "render": Path(a.render).name,
           "observer": {"e": e0, "n": n0, "mpd": h0}}

    # 2. zoom check against the first anchor
    t_ref = a.anchors[0]
    m = np.zeros((H, W), np.uint8)
    m[int(0.31 * H):int(0.62 * H), :] = 255
    zoom = []
    for t in np.round(np.arange(0.0, t_ref, 0.5), 1):
        s, n = zoom_scale(gray(t), gray(t_ref), m, m)
        zoom.append({"t": float(t), "scale_to_anchor": round(s, 3), "inliers": n})
    settled = min([z["t"] for z in zoom if abs(z["scale_to_anchor"] - 1) <= 0.015 and
                   all(abs(y["scale_to_anchor"] - 1) <= 0.015 for y in zoom if y["t"] >= z["t"])] + [t_ref])
    res["zoom"] = {"vs_frame": t_ref, "series": zoom, "settled_from_s": settled}
    print("zoom vs", t_ref, "s:", [(z["t"], z["scale_to_anchor"]) for z in zoom], "-> settled from", settled, "s")

    # 3. anchors: full-range heading search, then one focal length for all
    ys, cams = [], []
    for t in a.anchors:
        y = skyline(bgr(t))
        cam, st = fit_frame(y, ref, a.f0, 200, 420, free_f=True, step=0.25)
        ys.append(y)
        cams.append(cam)
        print(f"anchor t={t:5.1f}: psi {cam.psi:7.2f}  f {cam.f:6.0f}  med {st['med']:.1f} px  inl {st['inl']:.2f}")
    cams = [Camera(c.psi, c.th, c.ph, float(np.median([k.f for k in cams])), c.w, c.h) for c in cams]
    f, cams = joint_focal(ys, cams, ref)
    anchors = {}
    for t, y, c in zip(a.anchors, ys, cams):
        cam, st = fit_frame(y, ref, f, c.psi - 2, c.psi + 2)
        anchors[t] = (cam, st)
    res["focal_px"] = round(f, 1)
    res["hfov_deg"] = round(float(np.degrees(2 * np.arctan(W / 2 / f))), 2)
    res["anchors"] = [{"t": t, "psi": round(c.psi, 2), "pitch": round(c.th, 2), "roll": round(c.ph, 2),
                       "med_px": round(s["med"], 2), "inl": round(s["inl"], 2)} for t, (c, s) in anchors.items()]
    print(f"joint focal length {f:.1f} px (HFOV {res['hfov_deg']} deg)")

    band = (int(0.41 * H), int(0.57 * H))
    load = gray

    def heading(t, xmin=0, xmax=None):
        """Camera for frame t: own skyline fit if good, else chained from the nearest anchor."""
        ta = min(anchors, key=lambda s: abs(s - t))
        ca = anchors[ta][0]
        step = 0.1 if t >= ta else -0.1
        ts = [round(x, 1) for x in np.arange(ta, t + step / 2, step)]
        xs = (60, W - 220) if xmax is None else (max(60, xmin), int(xmax) - 20)
        if xmin:
            xs = (int(xmin) + 20, W - 60)
        ch = chain_headings(load, ts, ca.psi, f, xs[0], xs[1], band[0], band[1])[ts[-1]] if len(ts) > 1 else ca.psi
        y = skyline(bgr(t))
        cam, st = fit_frame(y, ref, f, ch - 3, ch + 3, xmin=xmin, xmax=xmax)
        use = "fit" if (st["med"] <= GOOD["med"] and st["inl"] >= GOOD["inl"]) else "chain"
        if use == "chain":
            cam = Camera(ch % 360, cam.th, cam.ph, f, W, H)
        return cam, st, ch % 360, use

    # 5a. left obstruction: bright occluder on the left, edge = leftmost strong bright->dark step on the ridge rows
    left = []
    for item in a.left:
        t, x_eye = (float(v) for v in item.split(":"))
        if t < settled:
            print(f"left  t={t}: skipped, zoom not settled")
            continue
        # rows where the scene just right of the edge is dark (the distant ridge): there the white casing
        # stands out; on rows of white buildings the edge is weak and a facade edge can win
        g = gray(t).astype(float)
        xi = int(round(x_eye))
        rows = [r for r in range(int(0.40 * H), int(0.56 * H), 2) if g[r - 1:r + 2, xi + 8:xi + 20].mean() < 140
                and g[r - 1:r + 2, xi - 20:xi - 8].mean() > 165]
        x0 = xi - 12
        e = [(r, x, s) for r, x, s in vertical_edge(gray(t), rows, x0, x0 + 25, sign=-1, rel=0.95, min_strength=25)
             if np.isfinite(x)]
        if len(e) < 3:
            print(f"left  t={t}: no edge near x={x_eye}")
            continue
        xe = float(np.median([x for _, x, _ in e]))
        e = [(r, x, s) for r, x, s in e if abs(x - xe) < 4]
        cam, st, ch, use = heading(t, xmin=xe + 15)
        azs = [float(cam.unproject([x], [r])[0][0]) for r, x, _ in e]
        left.append({"t": t, "edge_x": round(xe, 1), "edge_x_eye": x_eye, "rows": len(e), "bearing": round(float(np.median(azs)), 2),
                     "psi": round(cam.psi, 2), "psi_chain": round(ch, 2), "source": use,
                     "fit_med_px": round(st["med"], 2), "fit_inl": round(st["inl"], 2)})
        print("left ", left[-1])

    # 5b. right obstruction: sky meeting the wall on its right, on sky rows
    right = []
    for t in a.right:
        rows = list(range(int(0.375 * H), int(0.46 * H), 20))
        e = [(r, x, s) for r, x, s in vertical_edge(gray(t), rows, int(0.62 * W), W - 2, sign=-1, rel=0.9, min_strength=100)
             if np.isfinite(x)]
        if len(e) < 3:
            continue
        xe = float(np.median([x for _, x, _ in e]))
        cam, st, ch, use = heading(t, xmax=min(x for _, x, _ in e) - 12)
        azs = [float(cam.unproject([x], [r])[0][0]) for r, x, _ in e]
        right.append({"t": t, "edge_x": round(xe, 1), "rows": len(e), "bearing": round(float(np.median(azs)), 2),
                      "bearing_span": [round(min(azs), 2), round(max(azs), 2)],
                      "psi": round(cam.psi, 2), "psi_chain": round(ch, 2), "source": use,
                      "fit_med_px": round(st["med"], 2), "fit_inl": round(st["inl"], 2)})
        print("right", right[-1])

    L = float(np.median([r["bearing"] for r in left]))
    Rb = float(np.median([r["bearing"] for r in right]))
    arc = (Rb - L) % 360
    # the next hard obstruction beyond the left edge: first bearing whose skyline rises above 8 deg
    az_w = (ref.az - 200) % 360 + 200
    beyond = [x for x, e_ in zip(az_w, ref.el) if x < L and e_ > 8.0]
    partial_to = float(max(beyond)) if beyond else None
    res["left_edge"] = {"frames": left, "bearing": round(L, 1),
                        "spread": [round(min(r["bearing"] for r in left), 1), round(max(r["bearing"] for r in left), 1)],
                        "cause": "hanging AC outdoor unit", "next_hard_obstruction_deg": round(partial_to, 1) if partial_to else None}
    res["right_edge"] = {"frames": right, "bearing": round(Rb, 1),
                         "spread": [round(min(r["bearing"] for r in right), 1), round(max(r["bearing"] for r in right), 1)],
                         "cause": "balcony side wall"}
    res["sector"] = {"from_deg": round(L, 1), "to_deg": round(Rb % 360, 1), "arc_deg": round(arc, 1),
                     "centre_deg": round((L + arc / 2) % 360, 1)}
    print("sector", res["sector"], "| partial shadow from", partial_to)

    # 6. overlays and map
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    bld = hkgeo.load_vector("buildings", (e0 - 3000, n0 - 3000, e0 + 3000, n0 + 3000), pad=0)
    marks = []
    for nm in a.marks:
        s = bld[bld["BuildingNameEN"].fillna("").str.lower() == nm.lower()]
        s = s[np.isfinite(s["TopHeight"].astype(float))]
        if len(s):
            r = s.loc[s["TopHeight"].astype(float).idxmax()]
            c = r.geometry.centroid
            d = float(np.hypot(c.x - e0, c.y - n0))
            marks.append((nm, float(np.degrees(np.arctan2(c.x - e0, c.y - n0)) % 360),
                          float(np.degrees(np.arctan((float(r["TopHeight"]) - h0) / d)))))
    panels = []
    for t, side in zip(a.show, ("left", "right")):
        row = next((r for r in (left if side == "left" else right) if abs(r["t"] - t) < 1e-6), None)
        if row is None:
            continue
        cam, _, _, _ = heading(t, xmin=row["edge_x"] + 15) if side == "left" else heading(t, xmax=row["edge_x"] - 12)
        yrow = int(0.495 * H)
        xe = row["edge_x"]
        lab = f"{'AC unit' if side == 'left' else 'wall'} edge {row['bearing']:.0f} deg"
        im = overlay(bgr(t), cam, ref, crop=(int(0.31 * H), int(0.65 * H)), marks=marks, edges=[(xe, yrow, lab)],
                     title=f"t = {t:.1f} s, heading {cam.psi:.1f} deg", keep=(L, Rb))
        panels.append(im)
    if len(panels) == 2:
        gap = np.full((panels[0].shape[0], 16, 3), 255, np.uint8)
        cv2.imwrite(str(outdir / "balcony_limits.jpg"), np.hstack([panels[0], gap, panels[1]]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    sector_map(outdir / "balcony_sector_map.png", res, a.registry, a.old_sector, partial_to)
    (outdir / "calibration.json").write_text(json.dumps(res, indent=1))
    print("wrote", outdir)


def sector_map(path, res, registry, old, partial_to, R_km=7.6):
    """Plan view: measured clear arc, AC partial-shadow wedge, old planning sector, registry sites."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Wedge
    from matplotlib.colors import LightSource
    e0, n0 = res["observer"]["e"], res["observer"]["n"]
    Rm = R_km * 1000
    B = (e0 - Rm, n0 - Rm, e0 + Rm, n0 + Rm)
    dem, tr = hkgeo.load_dem(B, res=20)
    water = ~np.isfinite(dem) | (dem <= 1.0)
    z = np.where(np.isfinite(dem), dem, 0)
    hs = LightSource(azdeg=315, altdeg=40).hillshade(z, vert_exag=2.0, dx=20, dy=20)
    rgb = np.dstack([0.55 + 0.42 * hs] * 3)
    rgb[water] = (0.93, 0.95, 0.96)
    TXT, TXT2, BLUE, ORANGE, GREY = "#191919", "#666666", "#257de0", "#f47230", "#8c8c8c"
    fig, ax = plt.subplots(figsize=(10.5, 10.5), dpi=150)
    ext = ((tr.c - e0) / 1000, (tr.c + tr.a * dem.shape[1] - e0) / 1000, (tr.f + tr.e * dem.shape[0] - n0) / 1000, (tr.f - n0) / 1000)
    ax.imshow(rgb, extent=ext, origin="upper", interpolation="bilinear")
    s = res["sector"]

    def th(b):        # compass bearing -> matplotlib angle
        return 90 - b
    L, Rr = s["from_deg"], s["to_deg"]
    ax.add_patch(Wedge((0, 0), R_km, th(Rr), th(L), facecolor=BLUE, alpha=0.20, edgecolor=BLUE, lw=2.0, zorder=2))
    if partial_to is not None:
        ax.add_patch(Wedge((0, 0), R_km, th(L), th(partial_to), facecolor="none", edgecolor=ORANGE, hatch="///",
                           lw=1.5, zorder=2))
    ax.add_patch(Wedge((0, 0), R_km * 0.985, th(old[1]), th(old[0]), facecolor="none", edgecolor=TXT, lw=1.2,
                       ls=(0, (5, 4)), zorder=3))
    for b, txt, col in ((L, f"{L:.0f}°\nAC unit", BLUE), (Rr, f"{Rr:.0f}°\nwall", BLUE),
                        (old[0], f"old {old[0]:.0f}°", TXT2), (old[1], f"old {old[1]:.0f}°", TXT2)):
        r = R_km * (1.04 if "old" not in txt else 0.90)
        x, y = r * np.sin(np.radians(b)), r * np.cos(np.radians(b))
        ax.text(x, y, txt, ha="center", va="center", fontsize=10, color=TXT if "old" not in txt else TXT2,
                fontweight="bold" if "old" not in txt else "normal",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8), zorder=6)
    if partial_to is not None:
        b = (L + partial_to) / 2
        xa, ya = R_km * 0.55 * np.sin(np.radians(b)), R_km * 0.55 * np.cos(np.radians(b))
        xt, yt = R_km * 0.62 * np.sin(np.radians(b - 14)), R_km * 0.62 * np.cos(np.radians(b - 14))
        ax.annotate(f"AC unit shadow {partial_to:.0f}–{L:.0f}°\npartial: est. 6–14 dB extra (not measured)\nRavana Garden blocks below {partial_to:.0f}°",
                    xy=(xa, ya), xytext=(xt, yt), fontsize=9, color=TXT, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1.2),
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=ORANGE, alpha=0.95), zorder=6)
    reg = json.loads(Path(registry).read_text())
    for feat in reg["features"]:
        p = feat["properties"]
        if "home" in p["roles"]:
            continue
        dx, dy = (p["hk80"]["e"] - e0) / 1000, (p["hk80"]["n"] - n0) / 1000
        b = np.degrees(np.arctan2(dx, dy)) % 360
        inside = ((b - L) % 360) <= s["arc_deg"]
        ax.plot([0, dx], [0, dy], color=BLUE if inside else GREY, lw=1.6 if inside else 1.0,
                ls="-" if inside else (0, (2, 3)), zorder=4)
        ax.plot(dx, dy, "o", ms=8, mfc="white", mec=TXT, mew=1.6, zorder=5)
        ax.text(dx + 0.15, dy + 0.15, f"{p['id']} {p['name']}\n{b:.0f}°, {np.hypot(dx, dy):.1f} km",
                fontsize=8.5, color=TXT, zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    ax.plot(0, 0, marker="*", ms=16, mfc=ORANGE, mec=TXT, zorder=7)
    ax.text(0.2, -0.35, "Home balcony (S-001)", fontsize=9, color=TXT, zorder=7,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.set_xlim(-R_km, R_km)
    ax.set_ylim(-R_km, R_km)
    ax.set_aspect("equal")
    ax.set_xlabel("km east of the balcony", color=TXT2)
    ax.set_ylabel("km north of the balcony", color=TXT2)
    ax.tick_params(colors=TXT2)
    for sp in ax.spines.values():
        sp.set_color("#cccccc")
    ax.set_title(f"Balcony clear sector from the 2026-12-13 video: {L:.0f}° → {Rr:.0f}° ({s['arc_deg']:.0f}°)",
                 color=TXT, fontsize=13, loc="left")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc=BLUE, alpha=0.3, ec=BLUE, label="clear (measured)"),
                       Patch(fc="white", ec=ORANGE, hatch="///", label="AC unit partial shadow"),
                       Line2D([], [], color=TXT, ls=(0, (5, 4)), label=f"old planning sector {old[0]:.0f}°→{old[1]:.0f}°"),
                       Line2D([], [], color=BLUE, label="site inside the arc"),
                       Line2D([], [], color=GREY, ls=(0, (2, 3)), label="site behind the building")],
              loc="lower left", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
