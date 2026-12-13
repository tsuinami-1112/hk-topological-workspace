"""Calibrate phone photos and video frames against the synthetic skyline: where is the camera pointing?

A frame is matched to the skyline that analyses/balcony_render.py computes from the DTM, the canopy
layer and LandsD building tops (its --meta JSON). Once a frame's heading is known, any pixel in it
has a bearing, so the edge of an obstruction seen in the frame (a wall, an AC unit) becomes a sector
limit in degrees.

Camera model: pinhole, principal point at the image centre, no lens distortion (phone video is
already corrected). psi = azimuth of the optical axis (degrees clockwise from grid north; HK1980
grid convergence is ~0.01 deg in the New Territories, ignored), th = pitch (up positive),
ph = roll (degrees), f = focal length in pixels.

    from tools.camcal import Reference, Camera, skyline, fit_frame
    ref = Reference.from_render("out/balcony_render.json")
    y = skyline(cv2.imread("frame.jpg"))
    cam, stats = fit_frame(y, ref, f=1787, psi_lo=230, psi_hi=260)
    az, el = cam.unproject(x, y)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

R = np.radians


# ------------------------------------------------------------------ camera model
@dataclass
class Camera:
    psi: float
    th: float
    ph: float
    f: float
    w: int = 1080
    h: int = 1920

    @property
    def cx(self):
        return (self.w - 1) / 2

    @property
    def cy(self):
        return (self.h - 1) / 2

    def _basis(self):
        p, t = R(self.psi), R(self.th)
        fwd = np.array([np.sin(p) * np.cos(t), np.cos(p) * np.cos(t), np.sin(t)])
        rgt = np.array([np.cos(p), -np.sin(p), 0.0])
        up = np.array([-np.sin(p) * np.sin(t), -np.cos(p) * np.sin(t), np.cos(t)])
        return fwd, rgt, up

    def project(self, az, el):
        """Bearing/elevation (deg) -> pixel x, y and depth along the optical axis (z <= 0: behind)."""
        az, el = np.asarray(az, float), np.asarray(el, float)
        d = np.stack([np.sin(R(az)) * np.cos(R(el)), np.cos(R(az)) * np.cos(R(el)), np.sin(R(el))], -1)
        fwd, rgt, up = self._basis()
        z = d @ fwd
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v = self.f * (d @ rgt) / z, self.f * (d @ up) / z
        c, s = np.cos(R(self.ph)), np.sin(R(self.ph))
        return self.cx + u * c + v * s, self.cy - (-u * s + v * c), z

    def unproject(self, x, y):
        """Pixel x, y -> bearing (0-360) and elevation, degrees."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        fwd, rgt, up = self._basis()
        u2, v2 = x - self.cx, self.cy - y
        c, s = np.cos(R(self.ph)), np.sin(R(self.ph))
        u, v = u2 * c - v2 * s, u2 * s + v2 * c
        d = self.f * fwd + np.multiply.outer(u, rgt) + np.multiply.outer(v, up)
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)
        return np.degrees(np.arctan2(d[..., 0], d[..., 1])) % 360, np.degrees(np.arcsin(d[..., 2]))


# ------------------------------------------------------------------ reference skyline
@dataclass
class Reference:
    az: np.ndarray          # unwrapped bearings (deg), ascending
    el: np.ndarray          # skyline elevation (deg) at each bearing
    labels: dict            # name -> [az, el, dist_m]
    meta: dict

    @classmethod
    def from_render(cls, path):
        m = json.loads(Path(path).read_text())
        sky = np.asarray(m["sky"], float)
        return cls(az=m["az0"] + m["res"] * np.arange(len(sky)), el=sky, labels=m.get("labels", {}), meta=m)

    def rows(self, cam: Camera, xs):
        """Image row of the reference skyline at columns xs (NaN where it is out of view)."""
        sel = np.abs(((self.az - cam.psi + 180) % 360) - 180) < 40
        x, y, z = cam.project(self.az[sel], self.el[sel])
        ok = z > 0
        x, y = x[ok], y[ok]
        o = np.argsort(x)
        return np.interp(xs, x[o], y[o], left=np.nan, right=np.nan)


# ------------------------------------------------------------------ skyline detection
def _gray_lab(bgr):
    import cv2
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128


def sky_mask(bgr):
    """Overcast-sky mask: bright, grey, smooth. Thin cloud edges are closed vertically."""
    import cv2
    L, A, B = _gray_lab(bgr)
    g = cv2.GaussianBlur(L, (0, 0), 1.2)
    grad = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    tex = cv2.blur(grad, (7, 7))
    sky = ((L > 150) & (tex < 14) & (np.hypot(A, B) < 12)).astype(np.uint8)
    sky = cv2.morphologyEx(sky, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    sky = cv2.morphologyEx(sky, cv2.MORPH_CLOSE, np.ones((41, 5), np.uint8))
    return sky.astype(bool)


def skyline(bgr, band=(0.32, 0.65), minrun=25, haze_px=45):
    """Row of the sky/ground boundary in each column (NaN where none is found).

    Searches the band of rows given as fractions of the image height (the horizon sits near the
    middle of a level phone frame), takes the bottom of the first tall run of sky pixels, then moves
    up onto hazy distant ridges that the colour mask counts as sky: the first 6-row run at least 20
    levels darker than the sky just above, if it lies within haze_px of the first answer.
    """
    import cv2
    from scipy.ndimage import uniform_filter1d
    H, W = bgr.shape[:2]
    y0, y1 = int(band[0] * H), int(band[1] * H)
    sky = sky_mask(bgr)
    L = cv2.GaussianBlur(_gray_lab(bgr)[0], (0, 0), 2.0)
    y_base = np.full(W, np.nan)
    for x in range(W):
        idx = np.flatnonzero(sky[y0:y1, x])
        if idx.size == 0:
            continue
        br = np.flatnonzero(np.diff(idx) > 1)
        st, en = np.r_[idx[0], idx[br + 1]], np.r_[idx[br], idx[-1]]
        ok = np.flatnonzero((en - st) >= minrun)
        if ok.size:
            y_base[x] = y0 + en[ok[0]] + 1
    ref = np.full(W, np.nan)
    for x in np.flatnonzero(np.isfinite(y_base)):
        yb = int(y_base[x])
        seg = L[max(y0, yb - 160):max(y0 + 1, yb - 2), x]
        if seg.size > 10:
            ref[x] = np.percentile(seg, 90)
    good = np.isfinite(ref)
    y = y_base.copy()
    if good.sum() > 10:
        ref = uniform_filter1d(np.interp(np.arange(W), np.flatnonzero(good), ref[good]), 61)
        for x in np.flatnonzero(np.isfinite(y_base)):
            yb = int(y_base[x])
            top = max(y0, yb - 220)
            col = L[top:yb + 1, x] < ref[x] - 20
            if col.size < 8:
                continue
            hit = np.flatnonzero(np.convolve(col.astype(int), np.ones(6, int), "valid") == 6)
            if hit.size and yb - (top + hit[0]) < haze_px:
                y[x] = top + hit[0]
    y[y < y0 + 20] = np.nan
    return y


# ------------------------------------------------------------------ fitting
def _resid(cam, ref, xs, yd, miss=40.0):
    r = yd - ref.rows(cam, xs)
    r[~np.isfinite(r)] = miss
    return r


def fit_frame(ydet, ref, f, psi_lo, psi_hi, xmin=0, xmax=None, free_f=False, step=0.2, w=None, h=None):
    """Heading, pitch and roll (and optionally f) that best lay the reference skyline on the detected one.

    Grid search over psi with pitch from the median offset, then a robust (soft-L1) least-squares
    refinement. Columns outside [xmin, xmax) are ignored (use it to mask a wall or AC unit).
    Returns (Camera, {'med': median |residual| px, 'inl': share within 5 px, 'n': columns used}).
    """
    from scipy.optimize import least_squares
    ydet = np.asarray(ydet, float).copy()
    W = len(ydet) if w is None else w
    H = h or int(round(W * 16 / 9))
    ydet[:max(0, int(xmin))] = np.nan
    if xmax is not None:
        ydet[int(xmax):] = np.nan
    xs = np.flatnonzero(np.isfinite(ydet)).astype(float)
    yd = ydet[xs.astype(int)]
    best = None
    for psi in np.arange(psi_lo, psi_hi + 1e-9, step):
        cam = Camera(psi, 0.0, 0.0, f, W, H)
        r = yd - ref.rows(cam, xs)
        if np.isfinite(r).sum() < 0.3 * len(xs):
            continue
        off = np.nanmedian(r)
        c = np.mean(np.minimum(np.abs(r[np.isfinite(r)] - off), 25))
        if best is None or c < best[0]:
            best = (c, psi, off)
    if best is None:
        raise ValueError("no heading in range puts the reference skyline in view")
    _, psi, off = best
    th0 = float(np.degrees(np.arctan(off / f)))
    if free_f:
        fun = lambda p: _resid(Camera(p[0], p[1], p[2], p[3], W, H), ref, xs, yd)   # noqa: E731
        p0 = [psi, th0, 0.0, f]
    else:
        fun = lambda p: _resid(Camera(p[0], p[1], p[2], f, W, H), ref, xs, yd)       # noqa: E731
        p0 = [psi, th0, 0.0]
    sol = least_squares(fun, p0, loss="soft_l1", f_scale=5.0, diff_step=1e-4)
    p = list(sol.x) + ([] if free_f else [f])
    cam = Camera(p[0] % 360, p[1], p[2], p[3], W, H)
    r = _resid(cam, ref, xs, yd)
    return cam, {"med": float(np.median(np.abs(r))), "inl": float(np.mean(np.abs(r) < 5)), "n": int(len(xs))}


def joint_focal(ydets, cams, ref, masks=None):
    """One focal length shared by several frames (each keeps its own heading, pitch and roll)."""
    from scipy.optimize import least_squares
    data = []
    for i, (yd_all, cam) in enumerate(zip(ydets, cams)):
        yd_all = np.asarray(yd_all, float).copy()
        if masks and masks[i]:
            lo, hi = masks[i]
            yd_all[:lo] = np.nan
            yd_all[hi:] = np.nan
        xs = np.flatnonzero(np.isfinite(yd_all)).astype(float)
        data.append((xs, yd_all[xs.astype(int)], cam))

    def fun(p):
        out = []
        for i, (xs, yd, cam) in enumerate(data):
            c = Camera(p[1 + 3 * i], p[2 + 3 * i], p[3 + 3 * i], p[0], cam.w, cam.h)
            out.append(_resid(c, ref, xs, yd))
        return np.concatenate(out)

    p0 = [cams[0].f] + sum([[c.psi, c.th, c.ph] for c in cams], [])
    sol = least_squares(fun, p0, loss="soft_l1", f_scale=4.0, diff_step=1e-5)
    f = float(sol.x[0])
    out = [Camera(sol.x[1 + 3 * i] % 360, sol.x[2 + 3 * i], sol.x[3 + 3 * i], f, c.w, c.h) for i, c in enumerate(cams)]
    return f, out


# ------------------------------------------------------------------ frame-to-frame tracking
def pan_shift(a, b, x0, x1, y0, y1):
    """Horizontal/vertical shift of the scene from grey frame a to b (phase correlation) and its response."""
    import cv2
    win = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(np.float32(a[y0:y1, x0:x1]), np.float32(b[y0:y1, x0:x1]), win)
    return dx, dy, resp


def chain_headings(load, times, psi0, f, x0, x1, y0, y1, cx=539.5):
    """Integrate frame-to-frame pan shifts from psi0 at times[0] along times (either direction).

    Valid only while the zoom is fixed. A scene shift dx at window centre angle beta means the
    heading moved by beta - atan(tan(beta) + dx / f).
    """
    beta = np.arctan(((x0 + x1) / 2 - cx) / f)
    out, psi, prev = {times[0]: psi0}, psi0, load(times[0])
    for t in times[1:]:
        cur = load(t)
        dx, _, resp = pan_shift(prev, cur, x0, x1, y0, y1)
        psi += np.degrees(beta - np.arctan(np.tan(beta) + dx / f))
        out[t] = psi
        prev = cur
    return out


def zoom_scale(a, b, mask_a=None, mask_b=None):
    """Similarity scale mapping frame a onto frame b from SIFT matches (1.0 = same zoom)."""
    import cv2
    sift = cv2.SIFT_create(4000)
    ka, da = sift.detectAndCompute(a, mask_a)
    kb, db = sift.detectAndCompute(b, mask_b)
    good = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < 0.7 * n.distance]
    if len(good) < 12:
        return np.nan, 0
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    return float(np.hypot(M[0, 0], M[1, 0])), int(inl.sum())


# ------------------------------------------------------------------ obstruction edges
def vertical_edge(gray, rows, x_lo, x_hi, sign=-1, half=3, rel=0.6, min_strength=60.0):
    """Sub-pixel column of a near-vertical intensity edge on each row.

    sign=-1 finds bright-to-dark going right (sky meeting a wall on its right, or a white AC casing
    on the left meeting dark ground beyond it). Takes the leftmost transition at least `rel` of the
    row's strongest one, so a bright occluder on the left wins over edges further into the scene.
    Returns [(row, x or NaN, strength)].
    """
    import cv2
    g = cv2.GaussianBlur(np.float32(gray), (0, 0), 1.0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) * sign
    out = []
    for y in rows:
        band = gx[y - half:y + half + 1, x_lo:x_hi].mean(0)
        peak = float(band.max())
        if peak < min_strength:
            out.append((y, np.nan, peak))
            continue
        cand = np.flatnonzero((band >= rel * peak) & (band >= np.r_[band[1:], -np.inf]) & (band >= np.r_[-np.inf, band[:-1]]))
        i = int(cand[0])
        dx = 0.0
        if 0 < i < band.size - 1:
            a, b, c = band[i - 1], band[i], band[i + 1]
            den = a - 2 * b + c
            dx = 0.5 * (a - c) / den if den != 0 else 0.0
        out.append((y, x_lo + i + dx, float(band[i])))
    return out


# ------------------------------------------------------------------ drawing
def overlay(bgr, cam, ref, crop=None, marks=(), edges=(), title=None, label_min_m=300, span=20, keep=None):
    """Annotated copy of a frame: bearing scale, reference skyline, labelled landmarks, obstruction edges.

    marks: [(name, az, el)] extra points (e.g. a LandsD building top) that check the fit independently.
    edges: [(x, row, text)] obstruction edges, drawn as vertical lines.
    keep:  (az_from, az_to) clockwise; landmarks outside it (hidden behind an obstruction) get no label.
    """
    import cv2
    im = bgr.copy()
    y_top = crop[0] if crop else 0
    y_bot = crop[1] if crop else im.shape[0]
    sel = np.abs(((ref.az - cam.psi + 180) % 360) - 180) < span + 5
    x, y, z = cam.project(ref.az[sel], ref.el[sel])
    ok = (z > 0) & np.isfinite(x)
    cv2.polylines(im, [np.stack([x[ok], y[ok]], 1).astype(np.int32)], False, (255, 210, 0), 3, cv2.LINE_AA)
    for a in np.arange(np.floor(cam.psi - span), cam.psi + span + 1e-9, 1.0):
        xx, _, _ = cam.project([a], [0.0])
        X = int(round(float(xx[0])))
        if 0 <= X < im.shape[1]:
            big = a % 5 == 0
            cv2.line(im, (X, y_top), (X, y_top + (30 if big else 14)), (40, 40, 230), 3 if big else 2)
            if big:
                cv2.putText(im, f"{int(a % 360)}", (X + 4, y_top + 58), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (40, 40, 230), 3, cv2.LINE_AA)
    pts = list(marks) + [(n, a, e) for n, (a, e, d) in ref.labels.items()
                         if d >= label_min_m and abs(((a - cam.psi + 180) % 360) - 180) <= span]
    # one label per estate: towers sharing their first two words collapse to the highest one
    groups = {}
    for name, a, e in pts:
        key = " ".join(name.split()[:2])
        groups.setdefault(key, []).append((name, a, e))
    pts = [max(g, key=lambda t: t[2]) if len(g) == 1 else (k, *max(g, key=lambda t: t[2])[1:]) for k, g in groups.items()]
    placed, items = [], []
    for name, a, e in pts:
        if keep is not None and ((a - keep[0]) % 360) > ((keep[1] - keep[0]) % 360):
            continue
        xx, yy, zz = cam.project([a], [e])
        X, Y = int(round(float(xx[0]))), int(round(float(yy[0])))
        if 0 <= X < im.shape[1] and zz[0] > 0:
            items.append((X, Y, name))
    fs, th_ = 0.62, 2
    for X, Y, name in sorted(items):
        (tw, tht), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, fs, th_)
        x0 = int(min(max(4, X - tw // 2), im.shape[1] - tw - 4))
        ty = Y - 26
        while any(not (x0 + tw + 8 < bx0 or x0 > bx1 + 8 or ty + 6 < by0 or ty - tht - 6 > by1) for bx0, bx1, by0, by1 in placed):
            ty -= 24
        placed.append((x0, x0 + tw, ty - tht, ty + 4))
        cv2.line(im, (X, Y - 10), (X, ty + 4), (0, 230, 255), 1, cv2.LINE_AA)
        cv2.drawMarker(im, (X, Y), (0, 230, 255), cv2.MARKER_TRIANGLE_DOWN, 20, 3)
        cv2.putText(im, name, (x0, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(im, name, (x0, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 230, 255), th_, cv2.LINE_AA)
    for xe, row, text in edges:
        az, _ = cam.unproject([xe], [row])
        X = int(round(xe))
        cv2.line(im, (X, y_top + 70), (X, y_bot - 10), (40, 40, 230), 4)
        label = text or f"{float(az[0]):.0f} deg"
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
        tx = X + 14 if X < im.shape[1] * 0.6 else X - 14 - tw
        cv2.putText(im, label, (tx, y_top + 112), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 8, cv2.LINE_AA)
        cv2.putText(im, label, (tx, y_top + 112), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (40, 40, 230), 3, cv2.LINE_AA)
    if title:
        cv2.putText(im, title, (16, y_bot - 24), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(im, title, (16, y_bot - 24), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return im[y_top:y_bot] if crop else im


def with_f(cam: Camera, f: float) -> Camera:
    return replace(cam, f=f)
