import os
import sys
import numpy as np
import cv2
from pathlib import Path
import json
from dataclasses import dataclass


def download_nerf_synthetic(destination_path="nerf_synthetic"):
    """
    Download and extract the NeRF Synthetic dataset from Google Drive.
    Checks that all 8 scene subfolders exist before skipping download.
    """
    import gdown, zipfile, time, tempfile

    url = "https://drive.google.com/uc?id=1OsiBs2udl32-1CqTXCitmov4NQCYdA9g"

    print(f"Downloading NeRF Synthetic dataset to {destination_path}...")
    # time.sleep(10)

    with tempfile.TemporaryDirectory() as tmpdir:
        print("Temporary directory:", tmpdir)
        # You can create files inside it
        zip_path = os.path.join(tmpdir, "nerf_synthetic.zip")
        gdown.download(url, zip_path, quiet=False)

        print("Extracting...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(os.path.dirname(destination_path))
        unzipped = os.path.join(os.path.dirname(destination_path), "nerf_synthetic")
        os.rename(unzipped, destination_path)


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def load_image(path):
    if Path(path).exists():
        return cv2.imread(path)


def matcher(
    feats1: np.ndarray, feats2: np.ndarray, threshold: float = 0.8, binary: bool = False
):
    """
    feats1: (N1, D), feats2: (N2, D), with N2 >= 2
            float descriptors (binary=False) or packed uint8 bits (binary=True)
    Returns:
        matches: (M, 2) array of (index in feats1, index in feats2)
        ratios:  (M,) NNDR value of each kept match
    """
    if binary:
        # Unpack bytes to bits: (N, D) uint8 -> (N, 8*D) of 0/1
        b1 = np.unpackbits(feats1.astype(np.uint8), axis=1).astype(np.float32)
        b2 = np.unpackbits(feats2.astype(np.uint8), axis=1).astype(np.float32)

        # Hamming(a, b) = |a| + |b| - 2 a.b  (|.| = number of set bits)
        # Exact in float32: all values are integers well below 2^24.
        dists = b1.sum(axis=1)[:, None] + b2.sum(axis=1)[None, :] - 2.0 * b1 @ b2.T
    else:
        f1 = feats1.astype(np.float64)
        f2 = feats2.astype(np.float64)

        # L2(a, b) = sqrt(|a|^2 + |b|^2 - 2 a.b)
        sq1 = np.sum(f1**2, axis=1)[:, None]
        sq2 = np.sum(f2**2, axis=1)[None, :]
        dists = np.sqrt(np.maximum(sq1 + sq2 - 2.0 * f1 @ f2.T, 0.0))

    # Two smallest distances per row (unordered), then sort each pair
    idx = np.argpartition(dists, 1, axis=1)[:, :2]
    two = np.take_along_axis(dists, idx, axis=1)
    order = np.argsort(two, axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    two = np.take_along_axis(two, order, axis=1)

    ratios = two[:, 0] / np.maximum(two[:, 1], 1e-12)
    keep = ratios < threshold

    matches = np.stack([np.nonzero(keep)[0], idx[keep, 0]], axis=1)
    return matches, ratios[keep]


def view_dir_angle_deg(c2w_a, c2w_b, opencv_convention=True):
    """Angle between the optical axes."""
    # OpenCV: camera looks along +z. OpenGL/NeRF: along -z.
    sign = 1.0 if opencv_convention else -1.0
    za = sign * c2w_a[:3, 2]
    zb = sign * c2w_b[:3, 2]
    cos = np.dot(za, zb) / (np.linalg.norm(za) * np.linalg.norm(zb))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def pixels_to_rays(pts, K, c2w):
    """pts: (N, 2) pixel coords. c2w must be in OpenCV convention (z forward).
    Returns origins (N, 3) and unit directions (N, 3) in world frame."""
    pts_h = np.hstack([pts, np.ones((len(pts), 1))])
    d_cam = pts_h @ np.linalg.inv(K).T
    d_world = d_cam @ c2w[:3, :3].T
    d_world /= np.linalg.norm(d_world, axis=1, keepdims=True)
    o = np.broadcast_to(c2w[:3, 3], d_world.shape)
    return o, d_world


def ray_intersection(pts_a, pts_b, K, c2w_a, c2w_b, eps=1e-8):
    """
    Returns:
        gap:   (N,) distance between the closest points of the two rays (world units)
        point: (N, 3) triangulated point (midpoint of the closest points)
        valid: (N,) True if rays are non-parallel and the point is in front of both cameras
    """
    oa, da = pixels_to_rays(pts_a, K, c2w_a)
    ob, db = pixels_to_rays(pts_b, K, c2w_b)

    w = oa - ob
    b = np.sum(da * db, axis=1)
    d = np.sum(da * w, axis=1)
    e = np.sum(db * w, axis=1)
    denom = 1.0 - b**2

    parallel = denom < eps
    denom = np.where(parallel, 1.0, denom)
    ta = (b * e - d) / denom
    tb = (e - b * d) / denom

    pa = oa + ta[:, None] * da
    pb = ob + tb[:, None] * db
    gap = np.linalg.norm(pa - pb, axis=1)
    point = 0.5 * (pa + pb)
    valid = (~parallel) & (ta > 0) & (tb > 0)
    return gap, point, valid


def project(X, K, c2w):
    """X: (N, 3) world points -> (N, 2) pixels, and depth (N,)."""
    w2c = np.linalg.inv(c2w)
    Xc = X @ w2c[:3, :3].T + w2c[:3, 3]
    uv = Xc @ K.T
    return uv[:, :2] / uv[:, 2:3], Xc[:, 2]


def reproj_error(pts_a, pts_b, point, K, c2w_a, c2w_b):
    ua, _ = project(point, K, c2w_a)
    ub, _ = project(point, K, c2w_b)
    return np.maximum(
        np.linalg.norm(ua - pts_a, axis=1), np.linalg.norm(ub - pts_b, axis=1)
    )


@dataclass
class NerfScene:
    images: list  # (N, H, W) if gray else (N, H, W, 3) RGB (uint8)
    c2w: np.ndarray  # (N, 4, 4) camera-to-world poses
    K: np.ndarray  # (3, 3) intrinsics (shared by all frames)
    names: list  # (N) file stems, e.g. "r_0"
    split: str

    def __len__(self):
        return len(self.images)

    @property
    def w2c(self):
        return np.linalg.inv(self.c2w)


def load_nerf_synthetic(
    root,
    split="train",
    gray=False,
    white_bg=True,
    scale=1.0,
    max_frames=None,
    opencv_convention=True,
):
    """
    root:              scene folder containing transforms_<split>.json (e.g. data/lego)
    split:             "train" | "val" | "test"
    gray:              return grayscale images (what SIFT needs)
    white_bg:          composite RGBA onto white (True) or black (False)
    scale:             resize factor, intrinsics are scaled accordingly
    max_frames:        keep only the first N frames
    opencv_convention: convert poses from OpenGL (x right, y up, z back)
                       to OpenCV (x right, y down, z forward)
    """
    root = Path(root)
    with open(root / f"transforms_{split}.json") as f:
        meta = json.load(f)

    frames = meta["frames"][:max_frames]
    bg = 255.0 if white_bg else 0.0

    images, poses, names = [], [], []
    for fr in frames:
        path = root / fr["file_path"]
        if path.suffix == "":
            path = path.with_suffix(".png")

        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)  # BGRA
        if img is None:
            raise FileNotFoundError(path)

        if img.ndim == 3 and img.shape[2] == 4:
            alpha = img[..., 3:4].astype(np.float32) / 255.0
            rgb = img[..., :3].astype(np.float32)
            img = (rgb * alpha + bg * (1.0 - alpha)).round().astype(np.uint8)
        elif img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        if scale != 1.0:
            img = cv2.resize(
                img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )

        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY if gray else cv2.COLOR_BGR2RGB)
        images.append(img)
        poses.append(np.array(fr["transform_matrix"], dtype=np.float64))
        names.append(path.stem)

    c2w = np.stack(poses)
    if opencv_convention:
        c2w[:, :3, 1:3] *= -1.0  # flip the y and z camera axes

    H, W = images[0].shape[:2]
    f = 0.5 * W / np.tan(0.5 * meta["camera_angle_x"])  # W is already scaled
    # K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], dtype=np.float64)
    K = np.array(
        [[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1]], dtype=np.float64
    )

    return NerfScene(images, c2w, K, names, split)


def draw_matches(
    img_a, img_b, pts_a, pts_b, good, max_draw=None, radius=3, thickness=1, seed=0
):
    """
    img_a, img_b: images, (H, W) gray or (H, W, 3) RGB (any size)
    pts_a, pts_b: (N, 2) matched pixel coords (x, y), same order
    good:         (N,) bool mask, True = good match
    max_draw:     draw at most this many matches (random subset) to keep it readable
    Returns an RGB uint8 image.
    """

    def to_rgb(img):
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        return img.copy()

    a, b = to_rgb(img_a), to_rgb(img_b)
    ha, wa = a.shape[:2]
    hb, wb = b.shape[:2]

    # Side-by-side canvas, padded to the same height
    canvas = np.zeros((max(ha, hb), wa + wb, 3), np.uint8)
    canvas[:ha, :wa] = a
    canvas[:hb, wa:] = b

    good = np.asarray(good, bool)
    n = len(pts_a)
    sel = np.arange(n)
    if max_draw is not None and n > max_draw:
        sel = np.random.default_rng(seed).choice(n, max_draw, replace=False)

    GREEN, RED = (0, 255, 0), (255, 0, 0)  # RGB

    # Draw bad matches first so the good ones stay visible on top
    for ok in (False, True):
        color = GREEN if ok else RED
        for k in sel[good[sel] == ok]:
            p = tuple(np.round(pts_a[k]).astype(int))
            q = tuple(np.round(pts_b[k]).astype(int) + [wa, 0])
            cv2.line(canvas, p, q, color, thickness, cv2.LINE_AA)
            cv2.circle(canvas, p, radius, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, q, radius, color, -1, cv2.LINE_AA)

    # Legend
    n_good = int(good[sel].sum())
    n_bad = len(sel) - n_good
    cv2.putText(
        canvas,
        f"good: {n_good}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        GREEN,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"bad: {n_bad}",
        (10, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        RED,
        2,
        cv2.LINE_AA,
    )
    return canvas
