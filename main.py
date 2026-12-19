import time
from collections import defaultdict

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist

from detectors import make_detector
from tools import (
    draw_matches,
    load_nerf_synthetic,
    matcher,
    ray_intersection,
    reproj_error,
    view_dir_angle_deg,
)

# angle to the reference view (deg)from tools import load_nerf_synthetic, matcher
POV_BINS = [0, 10, 20, 30, 40, 50]
PHIS = range(0, 180, 45)  # same tilt directions for affine and projective

IMAGE_IDS = [0, 20, 40, 60, 80]
EPS = 3.0  # pixel tolerance for a correct match
MARGIN = 8  # ignore keypoints this close to the border
METRICS = ["repeatability", "precision", "matching score"]
SET = "lego"


# ---------- timing ----------
class TimedDetector:
    """Wraps a detector and records detection and matching times per experiment."""

    def __init__(self, name, detector):
        self.name = name
        self.detector = detector
        self.label = "reference"  # experiment currently running
        self.stats = defaultdict(lambda: {"detect": [], "match": [], "kpts": []})

    def __call__(self, img):
        start = time.perf_counter()
        d = self.detector(img)
        self.stats[self.label]["detect"].append(time.perf_counter() - start)
        self.stats[self.label]["kpts"].append(len(d.xy))
        return d

    def match(self, desc1, desc2, binary):
        start = time.perf_counter()
        out = matcher(desc1, desc2, binary=binary)
        self.stats[self.label]["match"].append(time.perf_counter() - start)
        return out

    def warmup(self, img):
        """Untimed first run, so lazy initialization does not skew the results."""
        d = self.detector(img)
        if len(d.xy) >= 2:
            matcher(d.desc, d.desc, binary=d.binary)


def print_times(detectors):
    print("\n---------- execution times ----------")
    print(
        f"{'experiment':<12}{'detector':<10}{'stage':<8}{'calls':>6}"
        f"{'mean ms':>10}{'median ms':>11}{'total s':>9}{'mean kpts':>11}"
    )
    # experiment names, in the order they were run
    labels = dict.fromkeys(label for det in detectors.values() for label in det.stats)
    for label in labels:
        for name, det in detectors.items():
            s = det.stats.get(label)
            if s is None:
                continue
            for stage in ("detect", "match"):
                if not s[stage]:
                    continue
                ms = 1000 * np.array(s[stage])
                kpts = f"{np.mean(s['kpts']):.0f}" if stage == "detect" else ""
                print(
                    f"{label:<12}{name:<10}{stage:<8}{len(ms):>6}"
                    f"{ms.mean():>10.1f}{np.median(ms):>11.1f}"
                    f"{ms.sum() / 1000:>9.2f}{kpts:>11}"
                )
        print()


# ---------- transformations: each returns (warped_image, H) ----------
def background(img):
    """Used to fill the pixel that have no data."""
    return float(np.median([img[0, 0], img[0, -1], img[-1, 0], img[-1, -1]]))


def scale_image(img, s):
    h, w = img.shape
    W, Hh = round(w * s), round(h * s)
    sx, sy = W / w, Hh / h

    H = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])

    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    out = cv2.resize(img, (W, Hh), interpolation=interp)
    return out, H


def rotate_image(img, angle):
    h, w = img.shape
    t = np.deg2rad(angle)
    cos, sin = np.cos(t), np.sin(t)
    cx, cy = (w - 1) / 2, (h - 1) / 2

    # enlarged canvas (1e-6 for float precision error)
    W = int(np.ceil(w * abs(cos) + h * abs(sin) - 1e-6))
    Hh = int(np.ceil(w * abs(sin) + h * abs(cos) - 1e-6))

    H = np.array(
        [
            [cos, sin, (W - 1) / 2 - cx * cos - cy * sin],
            [-sin, cos, (Hh - 1) / 2 + cx * sin - cy * cos],
            [0, 0, 1],
        ]
    )

    out = cv2.warpAffine(
        img, H[:2], (W, Hh), flags=cv2.INTER_CUBIC, borderValue=background(img)
    )
    return out, H


def affine_tilt(img, theta, phi):
    h, w = img.shape
    c = np.cos(np.deg2rad(theta))
    p = np.deg2rad(phi)
    cx, cy = (w - 1) / 2, (h - 1) / 2

    a11 = 1 - (1 - c) * np.cos(p) ** 2
    a12 = -(1 - c) * np.cos(p) * np.sin(p)
    a22 = 1 - (1 - c) * np.sin(p) ** 2

    H = np.array(
        [
            [a11, a12, cx - a11 * cx - a12 * cy],
            [a12, a22, cy - a12 * cx - a22 * cy],
            [0, 0, 1],
        ]
    )

    # fit the canvas to the transformed corners
    corners = np.float64([[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]])
    corners = cv2.perspectiveTransform(corners, H)[0]
    lo = np.floor(corners.min(0) + 1e-6)  # tolerance for float errors
    hi = np.ceil(corners.max(0) - 1e-6)
    size = (hi - lo + 1).astype(int).tolist()  # (width, height)
    L = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1]])
    H = L @ H

    # anti-aliasing along the compression direction
    sigma = 0.8 * np.sqrt(1 / c**2 - 1)
    blurred = directional_blur(img, sigma, phi)

    out = cv2.warpAffine(
        blurred, H[:2], size, flags=cv2.INTER_CUBIC, borderValue=background(img)
    )
    return out, H


def projective_tilt(img, theta, phi):
    h, w = img.shape
    cx, cy, f = (w - 1) / 2, (h - 1) / 2, max(w, h)
    c, s = np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))
    p = np.deg2rad(phi)
    cp, sp = np.cos(p), np.sin(p)

    a11 = 1 - (1 - c) * cp**2
    a12 = -(1 - c) * cp * sp
    a22 = 1 - (1 - c) * sp**2
    g1, g2 = -s * cp / f, -s * sp / f

    M = np.array([[a11, a12, 0], [a12, a22, 0], [g1, g2, 1]])
    C = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]])
    H = C @ M @ np.linalg.inv(C)

    # shift and enlarge so the closer side is not cut (it will grow)
    corners = np.float64([[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]])
    corners = cv2.perspectiveTransform(corners, H)[0]
    lo = np.floor(corners.min(0))
    size = (np.ceil(corners.max(0) - lo) + 1).astype(int).tolist()
    L = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1]])
    H = L @ H

    # same anti-aliasing as affine_tilt
    sigma = 0.8 * np.sqrt(1 / c**2 - 1)
    blurred = directional_blur(img, sigma, phi)

    out = cv2.warpPerspective(
        blurred, H, size, flags=cv2.INTER_CUBIC, borderValue=background(img)
    )
    return out, H


# ---------- evaluation ----------
def project(pts, H):
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(float), H).reshape(
        -1, 2
    )


def valid_mask(shape, H, out_shape):
    mask = cv2.warpPerspective(
        np.ones(shape, np.uint8), H, out_shape[::-1], flags=cv2.INTER_NEAREST
    )
    kernel = np.ones((2 * MARGIN + 1,) * 2, np.uint8)
    return cv2.erode(mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)


def inside(pts, mask):
    x, y = np.round(pts).astype(int).T
    ok = (x >= 0) & (y >= 0) & (x < mask.shape[1]) & (y < mask.shape[0])
    ok[ok] = mask[y[ok], x[ok]] > 0
    return ok


def errors(P, Q, H):
    D = cdist(project(P, H), Q)  # forward
    back = cdist(P, project(Q, np.linalg.inv(H)))  # backward
    return np.minimum(D, back, out=D)


def repeatability(P, Q, H):
    P = P[np.unique(np.round(P, 1), axis=0, return_index=True)[1]]
    Q = Q[np.unique(np.round(Q, 1), axis=0, return_index=True)[1]]
    D = errors(P, Q, H)
    nearest = D.argmin(1)
    mutual = D.argmin(0)[nearest] == np.arange(len(P))
    return np.sum(mutual & (D.min(1) < EPS)) / min(len(P), len(Q))


def evaluate(detector, img, d_ref, warped, H):
    d = detector(warped)
    if len(d_ref.xy) == 0 or len(d.xy) == 0:
        return [0.0, np.nan, 0.0]

    mask = valid_mask(img.shape, H, warped.shape)
    keep_ref = inside(project(d_ref.xy, H), mask)
    keep_new = inside(d.xy, mask)
    P, Q = d_ref.xy[keep_ref], d.xy[keep_new]
    if min(len(P), len(Q)) < 2:
        return [0.0, np.nan, 0.0]

    matches, _ = detector.match(
        d_ref.desc[keep_ref], d.desc[keep_new], binary=d_ref.binary
    )
    matches = np.asarray(matches).reshape(-1, 2).astype(int)
    correct = errors(P, Q, H)[matches[:, 0], matches[:, 1]] < EPS

    precision = correct.mean() if len(matches) else np.nan
    score = correct.sum() / min(len(P), len(Q))
    return [repeatability(P, Q, H), precision, score]


# ---------- experiments ----------
def sweep(detector, refs, values, transform):
    """transform(img, value) returns a list of (warped, H)."""
    results = []
    for v in values:
        scores = [
            evaluate(detector, img, d_ref, warped, H)
            for img, d_ref in refs
            for warped, H in transform(img, v)
        ]
        results.append(np.nanmean(scores, axis=0))
        print(v, np.round(results[-1], 2))
    return np.array(results)


def plot(title, values, curves, logx=False):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for j, ax in enumerate(axes):
        if all(np.isnan(res[:, j]).all() for res in curves.values()):
            ax.text(0.5, 0.5, "not available", ha="center", transform=ax.transAxes)
        for label, res in curves.items():
            ax.plot(values, res[:, j], marker="o", label=label)
        if logx:
            ax.set_xscale("log", base=2)
        ax.set(title=METRICS[j], ylim=(0, 1.05))
        ax.grid(True)
        ax.legend()
    fig.suptitle(title)


def directional_blur(img, sigma, phi):
    """Gaussian blur along direction phi only."""
    if sigma == 0:
        return img
    r = int(np.ceil(3 * sigma))
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    p = np.deg2rad(phi)
    u = x * np.cos(p) + y * np.sin(p)  # along phi
    v = -x * np.sin(p) + y * np.cos(p)  # across phi
    kernel = np.exp(-0.5 * ((u / sigma) ** 2 + (v / 0.3) ** 2))
    return cv2.filter2D(img, -1, kernel / kernel.sum())


# ---------- nerf pov: no homography, only the camera poses ----------
def match_views(scene, i, j, d_i, d_j, detector):
    """Returns matched pts in i, matched pts in j, correct mask, n keypoints."""
    shape = scene.images[i].shape
    mask = valid_mask(shape, np.eye(3), shape)  # same border margin as other tests
    keep_i, keep_j = inside(d_i.xy, mask), inside(d_j.xy, mask)
    P, Q = d_i.xy[keep_i], d_j.xy[keep_j]
    n = min(len(P), len(Q))
    if n < 2:
        return P[:0], Q[:0], np.zeros(0, bool), n

    matches, _ = detector.match(d_i.desc[keep_i], d_j.desc[keep_j], binary=d_i.binary)
    P, Q = P[matches[:, 0]], Q[matches[:, 1]]

    _, X, valid = ray_intersection(P, Q, scene.K, scene.c2w[i], scene.c2w[j])
    err = reproj_error(P, Q, X, scene.K, scene.c2w[i], scene.c2w[j])
    return P, Q, valid & (err < EPS), n


def sweep_pov(detector, scene, ref_ids, bins):
    """Average the metrics over all (reference, view) pairs in each angle bin."""
    features = {}

    def detect(i):
        if i not in features:
            features[i] = detector(scene.images[i])
        return features[i]

    scores = [[] for _ in bins[:-1]]
    for r in ref_ids:
        for i in range(len(scene)):
            angle = view_dir_angle_deg(scene.c2w[r], scene.c2w[i])
            b = np.searchsorted(bins, angle, side="right") - 1
            if i == r or b >= len(scores):
                continue
            _, _, correct, n = match_views(scene, r, i, detect(r), detect(i), detector)
            precision = correct.mean() if len(correct) else np.nan
            score = correct.sum() / n if n else 0.0
            scores[b].append([angle, precision, score])

    # column 0 (repeatability) stays NaN: it cannot be measured without depth
    mean_angles = np.full(len(scores), np.nan)
    results = np.full((len(scores), 3), np.nan)
    for b, s in enumerate(scores):
        if s:
            mean = np.nanmean(s, axis=0)
            mean_angles[b], results[b, 1:] = mean[0], mean[1:]
        print(
            f"{bins[b]}-{bins[b + 1]} deg ({len(s)} pairs, mean {mean_angles[b]:.1f})",
            np.round(results[b], 2),
        )
    return mean_angles, results


def show_pov_matches(detector, scene, i, j):
    img_i, img_j = scene.images[i], scene.images[j]
    P, Q, correct, _ = match_views(
        scene, i, j, detector(img_i), detector(img_j), detector
    )
    angle = view_dir_angle_deg(scene.c2w[i], scene.c2w[j])

    plt.figure(figsize=(14, 7))
    plt.imshow(draw_matches(img_i, img_j, P, Q, correct, max_draw=200))
    plt.title(f"{scene.names[i]} vs {scene.names[j]} ({angle:.1f} deg)")
    plt.axis("off")


def main():
    scene = load_nerf_synthetic("data/nerf_synthetic/" + SET, split="train", gray=True)

    detector_names = ["opencv", "kornia", "pycolmap"]
    detectors = {
        name: TimedDetector(name, make_detector(backend=name))
        for name in detector_names
    }
    for det in detectors.values():
        det.warmup(scene.images[IMAGE_IDS[0]])

    # reference features are specific to each detector
    refs = {
        name: [(scene.images[i], det(scene.images[i])) for i in IMAGE_IDS]
        for name, det in detectors.items()
    }

    def run_sweep(label, values, transform):
        """Run one sweep for every detector."""
        curves = {}
        for name, det in detectors.items():
            det.label = label
            print(f"{label} - {name}")
            curves[name] = sweep(det, refs[name], values, transform)
        return curves

    # scales = [0.25, 0.35, 0.5, 0.71, 1, 1.41, 2, 2.83, 4]
    # curves = run_sweep("scale", scales, lambda img, s: [scale_image(img, s)])
    # plot("Scale", scales, curves, logx=True)

    # angles = list(range(0, 181, 15))
    # curves = run_sweep("rotation", angles, lambda img, a: [rotate_image(img, a)])
    # plot("Rotation (deg)", angles, curves)

    tilts = list(range(0, 71, 10))
    affine = run_sweep(
        "affine",
        tilts,
        lambda img, t: [affine_tilt(img, t, phi) for phi in PHIS],
    )
    projective = run_sweep(
        "projective",
        tilts,
        lambda img, t: [projective_tilt(img, t, phi) for phi in PHIS],
    )
    for name in detectors:  # one figure per detector
        plot(
            f"Tilt (deg) - {name}",
            tilts,
            {"affine": affine[name], "projective": projective[name]},
        )

    # pov_curves = {}
    # for name, det in detectors.items():
    #     det.label = "pov"
    #     print(f"pov - {name}")
    #     # the angles depend only on the poses, so they are the same for all detectors
    #     mean_angles, pov_curves[name] = sweep_pov(det, scene, IMAGE_IDS, POV_BINS)
    # plot("NeRF point of view (deg)", mean_angles, pov_curves)

    # DEBUG
    # for name, det in detectors.items():
    #     show_pov_matches(det, scene, 0, 52)
    #     plt.suptitle(name)

    print_times(detectors)
    plt.show()


if __name__ == "__main__":
    main()
