"""All thresholds and grids of the protocol. Report these values with the results."""

from pathlib import Path

ROOT = Path(__file__).parent
ASSETS_DIR = ROOT / "assets"
RESULTS_DIR = ROOT / "results"
DATASET_DIR = ROOT / "dataset"
SEED = 0

# ---- evaluation protocol -------------------------------------------------
EPS_PX = 3.0  # correspondence / correct-match tolerance (pixels)
RATIO_TEST = 0.8  # Lowe ratio test d1 < RATIO_TEST * d2
SCALE_TOL = 1.5  # sizes agree if sigma_b/(sigma_a*s(a)) in [1/1.5, 1.5]
MASK_ERODE_PX = 5  # erosion of the valid-pixel mask (black borders)
RANSAC_PX = 3.0  # RANSAC reprojection threshold
H_SUCCESS_PX = 3.0  # homography success: mean corner error (reference frame) < 3 px
ORB_MAX_FEATURES = 2000
SMALL_PX, LARGE_PX = (
    8.0,
    32.0,
)  # keypoint size classes (original pixels), resolution study

# ---- data -----------------------------------------------------------------
IMAGE_LONG_SIDE = 800
SYNTHETIC_COUNT = 10  # README: use >= 10 varied images
QUICK_IMAGES, QUICK_LONG_SIDE = 3, 400

# OpenCV defaults, used as the alignment target for the other implementations
SIFT_PARAMS = dict(
    nfeatures=0, nOctaveLayers=3, contrastThreshold=0.04, edgeThreshold=10, sigma=1.6
)

GRID = dict(
    scale=[0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.4, 2.0],
    rotation=[0, 15, 30, 45, 60, 90, 120, 150, 180],
    affine_ratio=[1, 1.25, 1.5, 2, 3, 4],  # anisotropy sx/sy
    affine_shear=[0, 0.1, 0.2, 0.4, 0.6, 0.8],
    perspective=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],  # tilt strength
    brightness=[-80, -40, -20, 0, 20, 40, 80],  # grey levels
    contrast=[0.3, 0.5, 0.7, 1.0, 1.5, 2.0],
    noise=[0, 5, 10, 20, 30, 40],  # gaussian sigma, grey levels
    blur=[0, 0.5, 1, 2, 3, 4, 6],  # gaussian sigma, px
    jpeg=[100, 80, 60, 40, 20, 10, 5],  # quality
    resolution=[1.0, 0.75, 0.5, 0.35, 0.25, 0.125],
    dog_layers=[2, 3, 4, 5, 6],
    dog_sigma=[1.0, 1.6, 2.5, 4.0],
    sweep=dict(
        contrastThreshold=[0.01, 0.02, 0.04, 0.08, 0.16],
        edgeThreshold=[5, 10, 15, 20, 40],
        nOctaveLayers=[2, 3, 4, 5],
        sigma=[1.2, 1.6, 2.0, 2.4],
    ),
    bench_sizes=[160, 320, 640, 1280, 2560],
    threads=[1, 2, 4, 8],
    repeats=5,
)

QUICK_GRID = dict(
    scale=[0.25, 0.5, 1.0, 2.0],
    rotation=[0, 45, 90, 180],
    affine_ratio=[1, 2, 4],
    affine_shear=[0, 0.4, 0.8],
    perspective=[0, 0.3, 0.6],
    brightness=[-40, 0, 40],
    contrast=[0.5, 1.0, 2.0],
    noise=[0, 10, 30],
    blur=[0, 2, 4],
    jpeg=[100, 40, 10],
    resolution=[1.0, 0.5, 0.25],
    dog_layers=[2, 3, 5],
    dog_sigma=[1.6, 4.0],
    sweep=dict(
        contrastThreshold=[0.02, 0.04, 0.08],
        edgeThreshold=[5, 10],
        nOctaveLayers=[3, 4],
        sigma=[1.6],
    ),
    bench_sizes=[160, 320, 640],
    threads=[1, 2],
    repeats=2,
)
