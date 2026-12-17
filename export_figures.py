from pathlib import Path

import cv2
import numpy as np

from detectors import make_detector
from main6 import (
    EPS,
    TimedDetector,
    affine_tilt,
    errors,
    inside,
    match_views,
    project,
    projective_tilt,
    rotate_image,
    scale_image,
    valid_mask,
)
from tools import draw_matches, load_nerf_synthetic, view_dir_angle_deg

SCENE = "data/nerf_synthetic/lego"
OUT = Path("output/figures")
REF = 0
DETECTORS = ["opencv"]  # add "kornia", "pycolmap" if needed
MAX_DRAW = 100


def mask_overlay(img, mask):
    """Tints the ignored areas red."""
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    tint = bgr.copy()
    tint[mask == 0] = (0, 0, 255)
    return cv2.addWeighted(bgr, 0.6, tint, 0.4, 0)


def save_matches(name, img_a, img_b, P, Q, correct):
    rgb = draw_matches(img_a, img_b, P, Q, correct, max_draw=MAX_DRAW)
    cv2.imwrite(str(OUT / f"{name}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    print(f"{name}: {int(correct.sum())} correct out of {len(correct)} matches")


def match_warped(detector, img, warped, H, mask):
    """Same filtering and matching as evaluate(), but returns the matched points."""
    d_ref, d = detector(img), detector(warped)
    keep_ref = inside(project(d_ref.xy, H), mask)
    keep_new = inside(d.xy, mask)
    P, Q = d_ref.xy[keep_ref], d.xy[keep_new]
    if min(len(P), len(Q)) < 2:
        return P[:0], Q[:0], np.zeros(0, bool)

    m, _ = detector.match(d_ref.desc[keep_ref], d.desc[keep_new], binary=d_ref.binary)
    correct = errors(P, Q, H)[m[:, 0], m[:, 1]] < EPS
    return P[m[:, 0]], Q[m[:, 1]], correct


def main():
    scene = load_nerf_synthetic(SCENE, split="train", gray=True)
    detectors = {n: TimedDetector(n, make_detector(backend=n)) for n in DETECTORS}
    OUT.mkdir(exist_ok=True)
    img = scene.images[REF]
    cv2.imwrite(str(OUT / "reference.png"), img)

    # transformed images, masks and matches
    examples = {
        "scale_0_5": scale_image(img, 0.5),
        "scale_2": scale_image(img, 2),
        "rotation_30": rotate_image(img, 30),
        "affine_40": affine_tilt(img, 40, 45),
        "projective_40": projective_tilt(img, 40, 45),
    }
    for tag, (warped, H) in examples.items():
        mask = valid_mask(img.shape, H, warped.shape)
        cv2.imwrite(str(OUT / f"{tag}.png"), warped)
        cv2.imwrite(str(OUT / f"{tag}_mask.png"), mask_overlay(warped, mask))
        for name, det in detectors.items():
            P, Q, correct = match_warped(det, img, warped, H, mask)
            save_matches(f"{tag}_matches_{name}", img, warped, P, Q, correct)

    # viewpoint changes: views closest to the chosen angles
    angles = np.array([view_dir_angle_deg(scene.c2w[REF], c) for c in scene.c2w])
    angles[REF] = np.inf
    for target in (10, 25, 45):
        j = int(np.argmin(np.abs(angles - target)))
        print(f"pov_{target}: {scene.names[j]} ({angles[j]:.1f} deg)")
        cv2.imwrite(str(OUT / f"pov_{target}.png"), scene.images[j])
        for name, det in detectors.items():
            P, Q, correct, _ = match_views(
                scene, REF, j, det(img), det(scene.images[j]), det
            )
            save_matches(
                f"pov_{target}_matches_{name}", img, scene.images[j], P, Q, correct
            )

    print(f"images saved in {OUT.resolve()}")


if __name__ == "__main__":
    main()
