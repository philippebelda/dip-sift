"""Uniform detector wrapper. Conventions of Detection:
xy: pixel coords, (0,0) = centre of the top-left pixel; size: OpenCV-style diameter (~2 sigma for SIFT);
angle: degrees, direction (cos, sin) in image coordinates (y down). Only ratios of sizes are used by the
metrics, so a constant size factor between libraries cancels."""

from __future__ import annotations
import time
import warnings
from dataclasses import dataclass
import cv2
import numpy as np
from tools import to_gray

SIFT_PARAMS = dict(
    nfeatures=0, nOctaveLayers=3, contrastThreshold=0.04, edgeThreshold=10, sigma=1.6
)
ORB_MAX_FEATURES = 2000


@dataclass
class Detection:
    xy: np.ndarray
    size: np.ndarray
    angle: np.ndarray
    response: np.ndarray
    octave: np.ndarray
    desc: np.ndarray
    binary: bool = False
    detect_ms: float = 0.0
    describe_ms: float = (
        0.0  # 0 when detection and description are fused (kornia, pycolmap, ref)
    )

    def __len__(self):
        return len(self.xy)

    @property
    def total_ms(self):
        return self.detect_ms + self.describe_ms


def _empty(binary=False, d=128, t=(0.0, 0.0)):
    z = np.zeros(0, np.float32)
    return Detection(
        np.zeros((0, 2), np.float32),
        z,
        z,
        z,
        z,
        np.zeros((0, d), np.uint8 if binary else np.float32),
        binary,
        *t,
    )


def _octave(kps):
    o = np.array([k.octave for k in kps], dtype=np.int64) & 255
    return np.where(o >= 128, o - 256, o).astype(np.float32)


class CVDetector:
    """OpenCV SIFT / ORB / AKAZE / BRISK. Note: AKAZE.compute recomputes its scale space."""

    def __init__(self, name, **params):
        self.name = name
        if name == "sift":
            self.det = cv2.SIFT_create(**{**SIFT_PARAMS, **params})
        elif name == "orb":
            self.det = cv2.ORB_create(**{"nfeatures": ORB_MAX_FEATURES, **params})
        elif name == "akaze":
            self.det = cv2.AKAZE_create(**params)
        elif name == "brisk":
            self.det = cv2.BRISK_create(**params)
        else:
            raise ValueError(f"unknown detector {name}")
        self.binary = name != "sift"

    def __call__(self, img) -> Detection:
        g = to_gray(img)
        t0 = time.perf_counter()
        kps = self.det.detect(g, None)
        t1 = time.perf_counter()
        kps, desc = self.det.compute(g, kps)
        t2 = time.perf_counter()
        t = ((t1 - t0) * 1e3, (t2 - t1) * 1e3)
        if not kps or desc is None:
            return _empty(self.binary, t=t)
        return Detection(
            np.float32([k.pt for k in kps]),
            np.float32([k.size for k in kps]),
            np.float32([k.angle for k in kps]),
            np.float32([k.response for k in kps]),
            _octave(kps),
            desc,
            self.binary,
            *t,
        )


class KorniaSIFT:
    """kornia.feature.SIFTFeature (PyTorch). LAF -> (centre, scale, angle). Angle is taken from the
    image of the x axis under the LAF matrix, which is sign-convention safe."""

    def __init__(self, device="auto", num_features=8000, **_):
        import torch, kornia

        self.torch = torch
        self.num_features = num_features
        dev = (
            ("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else device
        )
        self.dev = torch.device(dev)
        self.model = kornia.feature.SIFTFeature(
            num_features=num_features, upright=False, rootsift=False, device=self.dev
        ).eval()
        self.binary = False

    TILE = 1200  # largest side processed at once
    PAD = 96  # context around each tile

    def _spans(self, n):
        """(start, end, keep_from, keep_to) for each tile along one axis."""
        if n <= self.TILE:
            return [(0, n, -np.inf, np.inf)]
        core = self.TILE - 2 * self.PAD
        spans = []
        for x0 in range(0, n, core):
            lo = -np.inf if x0 == 0 else x0
            hi = np.inf if x0 + core >= n else x0 + core
            spans.append((max(x0 - self.PAD, 0), min(x0 + core + self.PAD, n), lo, hi))
        return spans

    def _run(self, g):
        torch = self.torch
        t = torch.from_numpy(np.ascontiguousarray(g)).float().div(255)
        with torch.no_grad():
            out = self.model(t[None, None].to(self.dev))
        return [x[0].cpu().numpy() for x in out]  # lafs, resp, desc

    def __call__(self, img) -> Detection:
        g = to_gray(img)
        t0 = time.perf_counter()
        parts = []
        for top, bottom, ylo, yhi in self._spans(g.shape[0]):
            for left, right, xlo, xhi in self._spans(g.shape[1]):
                lafs, resp, desc = self._run(g[top:bottom, left:right])
                lafs[:, :, 2] += (left, top)  # back to full-image coordinates
                x, y = lafs[:, 0, 2], lafs[:, 1, 2]
                keep = (x >= xlo) & (x < xhi) & (y >= ylo) & (y < yhi)
                parts.append((lafs[keep], resp[keep], desc[keep]))
        ms = (time.perf_counter() - t0) * 1e3

        lafs, resp, desc = (np.concatenate(p) for p in zip(*parts))
        if len(lafs) == 0:
            return _empty(False, t=(ms, 0.0))
        # same global keypoint budget as without tiling
        best = np.argsort(-resp)[: self.num_features]
        lafs, resp, desc = lafs[best], resp[best], desc[best]

        A = lafs[:, :, :2]
        scale = np.sqrt(np.abs(np.linalg.det(A)))
        ang = np.degrees(np.arctan2(A[:, 1, 0], A[:, 0, 0]))
        return Detection(
            lafs[:, :, 2].astype(np.float32),
            (scale / 3.0).astype(np.float32),  # mr_size 6 -> ~2 sigma
            ang.astype(np.float32),
            resp.astype(np.float32),
            np.zeros(len(lafs), np.float32),
            desc.astype(np.float32),
            False,
            ms,
            0.0,
        )


class PycolmapSIFT:
    """pycolmap.Sift (CUDA if available). Handles keypoints as (x, y, scale, angle) or (x, y, a11, a12, a21, a22).
    VERIFY on your version: input range of extract() and the 0.5 px shift (HALF_PIXEL)."""

    HALF_PIXEL = 0.5

    def __init__(
        self,
        device="auto",
        contrastThreshold=0.04,
        nOctaveLayers=3,
        edgeThreshold=10,
        max_features=8192,
        **_,
    ):
        import pycolmap

        so = pycolmap.SiftExtractionOptions()
        so.max_num_features = max_features
        so.first_octave = -1  # image doubling, as OpenCV
        so.num_octaves = 8
        so.octave_resolution = int(nOctaveLayers)
        so.peak_threshold = contrastThreshold / nOctaveLayers
        so.edge_threshold = edgeThreshold
        # L2 instead of the default RootSIFT, to compare with the other backends
        if hasattr(so, "normalization") and hasattr(pycolmap, "Normalization"):
            so.normalization = pycolmap.Normalization.L2
        else:
            warnings.warn("pycolmap: could not set L2 descriptor normalization")

        fo = pycolmap.FeatureExtractionOptions()
        fo.sift = so
        if hasattr(fo, "max_image_size"):
            fo.max_image_size = 100000  # never let COLMAP downscale

        dev = {
            "auto": pycolmap.Device.auto,
            "cpu": pycolmap.Device.cpu,
            "cuda": pycolmap.Device.cuda,
        }[device]
        self.sift = pycolmap.Sift(fo, dev)
        self.binary = False

    def __call__(self, img) -> Detection:
        g = to_gray(img)
        t0 = time.perf_counter()
        try:
            kp, desc = self.sift.extract(g.astype(np.float32) / 255.0)
        except TypeError:
            kp, desc = self.sift.extract(g)
        ms = (time.perf_counter() - t0) * 1e3

        kp = np.asarray(kp)
        if len(kp) == 0:
            return _empty(False, t=(ms, 0.0))

        z = np.zeros(len(kp), np.float32)  # response and octave are not provided
        if kp.shape[1] >= 6:  # affine frame
            A = kp[:, 2:6].reshape(-1, 2, 2)
            size = 2 * np.sqrt(np.abs(np.linalg.det(A)))
            ang = np.degrees(np.arctan2(A[:, 1, 0], A[:, 0, 0]))
        else:  # (x, y, scale, angle in rad)
            size, ang = 2 * kp[:, 2], np.degrees(kp[:, 3])

        return Detection(
            (kp[:, :2] - self.HALF_PIXEL).astype(np.float32),
            size.astype(np.float32),
            ang.astype(np.float32),
            z,
            z,
            np.asarray(desc).astype(np.float32),
            False,
            ms,
            0.0,
        )


class RefSIFT:
    """Didactic NumPy SIFT (sift_ref.py). Slow: use on small images / ablations."""

    MAP = dict(
        nOctaveLayers="n_layers",
        contrastThreshold="contrast",
        edgeThreshold="edge_r",
        sigma="sigma0",
    )

    def __init__(self, **params):
        import sift_ref

        self.mod = sift_ref
        kw = {
            self.MAP.get(k, k): v
            for k, v in params.items()
            if self.MAP.get(k, k) in sift_ref.Options.__dataclass_fields__
        }
        self.opts = sift_ref.Options(**kw)
        self.binary = False

    def __call__(self, img) -> Detection:
        t0 = time.perf_counter()
        r = self.mod.sift(to_gray(img), self.opts)
        ms = (time.perf_counter() - t0) * 1e3
        if len(r["xy"]) == 0:
            return _empty(False, t=(ms, 0.0))
        return Detection(
            r["xy"].astype(np.float32),
            r["size"].astype(np.float32),
            r["angle"].astype(np.float32),
            r["response"].astype(np.float32),
            r["octave"].astype(np.float32),
            r["desc"].astype(np.float32),
            False,
            ms,
            0.0,
        )


def make_detector(backend="opencv", device="auto", **params):
    name = "sift"
    match backend:
        case "opencv":
            return CVDetector(name, **params)
        case "kornia":
            return KorniaSIFT(device, **params)
        case "pycolmap":
            # same SIFT parameters as OpenCV (unsupported ones are ignored)
            return PycolmapSIFT(device, **{**SIFT_PARAMS, **params})
        case "ref":
            return RefSIFT(**params)
        case _:
            raise ValueError(f"unknown backend {backend}")
