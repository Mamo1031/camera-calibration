"""
Camera calibration using Zhang's method (OpenCV).
Input : HEIC images of a chessboard
Output: intrinsic/extrinsic parameters, 3D box overlay, focal-length comparison,
        discussion experiments (effect of image count / orientation variety)
"""

import glob
import sys
from pathlib import Path

import cv2
import numpy as np
import pillow_heif
from PIL import Image

# ──────────────────────────────────────────────
# Parameters  ← edit here
# ──────────────────────────────────────────────
SQUARE_SIZE_MM = 27.0          # physical size of one square [mm]
CORNERS = (6, 8)               # internal corners (cols, rows)  = squares-1
IMAGE_GLOB = "input/*.HEIC"    # pattern for input images
DETECT_SCALE = 0.25            # scale factor for corner detection (original is 4284x5712)

# iPhone 15 main camera: 26 mm (35mm-film equivalent)
FOCAL_LENGTH_35MM_SPEC = 26.0  # [mm], 35mm-equivalent from spec sheet
SENSOR_WIDTH_35MM = 36.0       # [mm], reference full-frame width

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

# ──────────────────────────────────────────────
# 1. Load HEIC images → numpy BGR arrays
# ──────────────────────────────────────────────
pillow_heif.register_heif_opener()

image_paths = sorted(glob.glob(IMAGE_GLOB))
if not image_paths:
    sys.exit("No HEIC files found.")

print(f"Found {len(image_paths)} images.")

imgs_bgr = []
for p in image_paths:
    pil = Image.open(p).convert("RGB")
    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    imgs_bgr.append(bgr)

orig_h, orig_w = imgs_bgr[0].shape[:2]
img_w = int(orig_w * DETECT_SCALE)
img_h = int(orig_h * DETECT_SCALE)
print(f"Original size: {orig_w}x{orig_h}  →  working size: {img_w}x{img_h}")

# ──────────────────────────────────────────────
# 2. Find chessboard corners
# ──────────────────────────────────────────────
objp = np.zeros((CORNERS[0] * CORNERS[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CORNERS[0], 0:CORNERS[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE_MM

obj_points = []
img_points = []
valid_imgs = []

for path, bgr in zip(image_paths, imgs_bgr):
    small = cv2.resize(bgr, (img_w, img_h))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    ret, corners = cv2.findChessboardCorners(gray, CORNERS, flags)
    if ret:
        corners_sub = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1),
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        )
        obj_points.append(objp)
        img_points.append(corners_sub)
        valid_imgs.append((path, small))
        print(f"  [OK] {path}")
    else:
        print(f"  [--] {path}  (corners not found)")

n_valid = len(obj_points)
if n_valid < 4:
    sys.exit(f"Only {n_valid} valid images – need at least 4.")

print(f"\n{n_valid} / {len(image_paths)} images used for calibration.")

# ──────────────────────────────────────────────
# 3. Calibrate (Zhang's method)
# ──────────────────────────────────────────────
ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
    obj_points, img_points, (img_w, img_h), None, None
)

print(f"\nRMS reprojection error: {ret:.4f} px")
print("\nIntrinsic matrix K (working-image scale):")
print(K)
print("\nDistortion coefficients (k1, k2, p1, p2, k3):")
print(dist.ravel())

# ──────────────────────────────────────────────
# 4. Extrinsic parameters per image
# ──────────────────────────────────────────────
print("\n── Extrinsic parameters ─────────────────────────────────────────")
print(f"{'Image':<12} {'rx':>8} {'ry':>8} {'rz':>8}   {'tx(mm)':>9} {'ty(mm)':>9} {'tz(mm)':>9}  {'angle°':>7}")
print("-" * 80)
for (path, _), rvec, tvec in zip(valid_imgs, rvecs, tvecs):
    rx, ry, rz = rvec.ravel()
    tx, ty, tz = tvec.ravel()
    angle_deg = np.degrees(np.linalg.norm(rvec))
    print(f"{Path(path).stem:<12} {rx:>8.4f} {ry:>8.4f} {rz:>8.4f}   "
          f"{tx:>9.2f} {ty:>9.2f} {tz:>9.2f}  {angle_deg:>7.2f}")

# ──────────────────────────────────────────────
# 5. Focal-length comparison
# ──────────────────────────────────────────────
fx_px = K[0, 0]
fy_px = K[1, 1]
f_avg_px   = (fx_px + fy_px) / 2.0
fx_full    = fx_px / DETECT_SCALE
fy_full    = fy_px / DETECT_SCALE
f_avg_full = f_avg_px / DETECT_SCALE

# Diagonal method: axis-independent, robust for portrait/landscape
DIAGONAL_35MM = (SENSOR_WIDTH_35MM**2 + 24.0**2) ** 0.5   # 43.27 mm
img_diag_full = (orig_w**2 + orig_h**2) ** 0.5
f_35mm_diag = f_avg_full * DIAGONAL_35MM / img_diag_full

# Long-axis method: portrait image → sensor long axis = image height
f_35mm_landscape = fy_full * SENSOR_WIDTH_35MM / orig_h

print("\n── Focal length comparison ──────────────────────────────────────")
print(f"  Image size (full-res): {orig_w}×{orig_h} px  (portrait 3:4)")
print(f"  Calibrated  fx = {fx_px:.1f} px (working)  = {fx_full:.0f} px (full-res)")
print(f"  Calibrated  fy = {fy_px:.1f} px (working)  = {fy_full:.0f} px (full-res)")
print(f"  [Diagonal method]  f ≈ {f_35mm_diag:.1f} mm  (35mm-equiv)")
print(f"  [Long-axis method] f ≈ {f_35mm_landscape:.1f} mm  (35mm-equiv)")
print(f"  Spec (iPhone 15 1×): {FOCAL_LENGTH_35MM_SPEC:.1f} mm  (35mm-equiv)")
err_diag = abs(f_35mm_diag - FOCAL_LENGTH_35MM_SPEC)
err_long = abs(f_35mm_landscape - FOCAL_LENGTH_35MM_SPEC)
print(f"  Error [diagonal ]: {err_diag:.1f} mm ({err_diag/FOCAL_LENGTH_35MM_SPEC*100:.1f}%)")
print(f"  Error [long-axis]: {err_long:.1f} mm ({err_long/FOCAL_LENGTH_35MM_SPEC*100:.1f}%)")

# ──────────────────────────────────────────────
# 6. Draw 3D box on each valid image
# ──────────────────────────────────────────────
BOX_W = SQUARE_SIZE_MM * 3
BOX_D = SQUARE_SIZE_MM * 3
BOX_H = SQUARE_SIZE_MM * 3

axis_3d = np.float32([
    [0,     0,     0],
    [BOX_W, 0,     0],
    [BOX_W, BOX_D, 0],
    [0,     BOX_D, 0],
    [0,     0,    -BOX_H],
    [BOX_W, 0,    -BOX_H],
    [BOX_W, BOX_D,-BOX_H],
    [0,     BOX_D,-BOX_H],
])

def draw_box(img, corners_2d):
    c = corners_2d.reshape(-1, 2).astype(int)
    for i, j in [(0,1),(1,2),(2,3),(3,0)]:
        cv2.line(img, tuple(c[i]), tuple(c[j]), (0,255,0), 3)
    for i, j in [(4,5),(5,6),(6,7),(7,4)]:
        cv2.line(img, tuple(c[i]), tuple(c[j]), (0,0,255), 3)
    for i in range(4):
        cv2.line(img, tuple(c[i]), tuple(c[i+4]), (255,0,0), 3)

print("\nSaving output images …")
for (path, bgr), rvec, tvec in zip(valid_imgs, rvecs, tvecs):
    corners_2d, _ = cv2.projectPoints(axis_3d, rvec, tvec, K, dist)
    out = bgr.copy()
    draw_box(out, corners_2d)
    stem = Path(path).stem
    out_path = OUTPUT_DIR / f"{stem}_calib.jpg"
    cv2.imwrite(str(out_path), out)
    print(f"  {out_path}")

# ──────────────────────────────────────────────
# 7. Discussion 1 – Effect of number of images
# ──────────────────────────────────────────────
print("\n── Discussion 1: Effect of number of calibration images ─────────")
print(f"{'N images':<10} {'RMS (px)':>10} {'fx (px)':>10} {'fy (px)':>10} {'f_35mm diag (mm)':>18}")
print("-" * 65)

disc1_results = []
for n in range(2, n_valid + 1):
    obj_n = obj_points[:n]
    img_n = img_points[:n]
    try:
        rms_n, K_n, _, _, _ = cv2.calibrateCamera(
            obj_n, img_n, (img_w, img_h), None, None
        )
        fx_n = K_n[0, 0]
        fy_n = K_n[1, 1]
        f_avg_n_full = ((fx_n + fy_n) / 2.0) / DETECT_SCALE
        f_35mm_n = f_avg_n_full * DIAGONAL_35MM / img_diag_full
        disc1_results.append((n, rms_n, fx_n, fy_n, f_35mm_n))
        print(f"{n:<10} {rms_n:>10.4f} {fx_n:>10.1f} {fy_n:>10.1f} {f_35mm_n:>18.1f}")
    except cv2.error:
        print(f"{n:<10} {'calibration failed':>10}")

# ──────────────────────────────────────────────
# 8. Discussion 2 – Effect of orientation variety
# ──────────────────────────────────────────────
print("\n── Discussion 2: Effect of orientation variety ──────────────────")

# Compute rotation angle magnitude for each image
rot_angles = np.array([np.linalg.norm(r) for r in rvecs])
sorted_idx  = np.argsort(rot_angles)

# Low-variety: 5 images clustered near the median rotation
mid = len(sorted_idx) // 2
low_idx  = sorted_idx[mid-2 : mid+3]   # 5 images around median

# High-variety: 5 images evenly spread across the rotation range
step = max(1, (len(sorted_idx) - 1) // 4)
high_idx = sorted_idx[::step][:5]

def run_calib(indices, label):
    obj_s = [obj_points[i] for i in indices]
    img_s = [img_points[i] for i in indices]
    rms_s, K_s, _, _, _ = cv2.calibrateCamera(
        obj_s, img_s, (img_w, img_h), None, None
    )
    f_avg_s = ((K_s[0,0] + K_s[1,1]) / 2.0) / DETECT_SCALE
    f_35mm_s = f_avg_s * DIAGONAL_35MM / img_diag_full
    angles_s = np.degrees(rot_angles[list(indices)])
    spread   = angles_s.max() - angles_s.min()
    imgs_used = [Path(valid_imgs[i][0]).stem for i in indices]
    print(f"\n  [{label}]")
    print(f"    Images      : {imgs_used}")
    print(f"    Angle range : {angles_s.min():.1f}° – {angles_s.max():.1f}°  "
          f"(spread = {spread:.1f}°)")
    print(f"    RMS         : {rms_s:.4f} px")
    print(f"    f (35mm)    : {f_35mm_s:.1f} mm")
    return rms_s, f_35mm_s, spread

rms_low,  f_low,  spread_low  = run_calib(low_idx,  "Low variety  (5 images, similar angles)")
rms_high, f_high, spread_high = run_calib(high_idx, "High variety (5 images, diverse angles)")

print(f"\n  Comparison:")
print(f"    Low-variety  → RMS {rms_low:.4f} px,  f={f_low:.1f} mm  (spread {spread_low:.1f}°)")
print(f"    High-variety → RMS {rms_high:.4f} px,  f={f_high:.1f} mm  (spread {spread_high:.1f}°)")

print("\nDone.")
