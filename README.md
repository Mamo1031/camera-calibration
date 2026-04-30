# camera-calibration

Camera calibration using Zhang's method (OpenCV). Estimates intrinsic/extrinsic parameters from chessboard images, overlays a 3D box on each image, and compares the estimated focal length against the camera spec.

## Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/)

## Setup

```bash
uv sync
```

## Usage

1. Place chessboard images in `input/` (`.HEIC` or change `IMAGE_GLOB` in `calibrate.py`)
2. Set the parameters at the top of `calibrate.py`:

   | Parameter | Description |
   |---|---|
   | `SQUARE_SIZE_MM` | Physical size of one square [mm] |
   | `CORNERS` | Number of internal corners `(cols, rows)` |
   | `IMAGE_GLOB` | Glob pattern for input images |
   | `FOCAL_LENGTH_35MM_SPEC` | Camera spec focal length [mm, 35mm-equiv] |

3. Run:

```bash
uv run python calibrate.py
```

Output images (with 3D box overlay) are saved to `output/`.

## Output

- **Console**: RMS reprojection error, intrinsic matrix K, distortion coefficients, extrinsic parameters per image, focal length comparison
- **`output/`**: Each input image with a projected 3D box (green = bottom face, blue = top face, red = vertical edges)
