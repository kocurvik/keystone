# Keystone

**Keystone: Proper Refinement Matters More Than Accurate SfM Initialization**<br>
Sithu Aung, Viktor Kocur, Yaqing Ding, Torsten Sattler, Zuzana Kukelova

[Paper](https://arxiv.org/abs/2611.39121) | [Project page](https://keystone-refine.github.io/)

Keystone refines the cameras of a reconstruction. It takes initial poses and intrinsics from any source
(a feed-forward model such as Pi3X, VGGT-Ω or DVLT, a calibration tool, or the COLMAP model of another
method), matches the images, and runs rounds of triangulation and bundle adjustment. Only the cameras of the
initialization are used, not its depth or points.

This package is the method as a library and a command. The code that reproduces the paper's benchmarks is
on the [`main` branch](https://github.com/sithu31296/keystone/tree/main).

## Installation

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # a CUDA build of torch
pip install keystone-refine
```

The package is imported as `keystone`. The default matcher (LoMa) needs a GPU; the refinement runs on the
CPU. For the matchers of [vismatch](https://github.com/gmberton/vismatch): `pip install keystone-refine[vismatch]`.

## Command line

```bash
keystone --images path/to/images --init path/to/sparse/0 --output out          # cameras of a COLMAP model
keystone --images path/to/images --init examples/pi3x.py:predict --output out  # cameras of a feed-forward model
```

The refined COLMAP model is written to `out/sparse`. The initial cameras (`cameras.h5`), the matches
(`matches.h5`), the options (`config.yaml`) and a report (`report.json`) are kept in `out`; the cameras and
matches are reused when the command runs again.

`--init` is a COLMAP model of the images, a `cameras.h5` file, or `file.py:function` / `module:function`
naming a function that returns the `keystone.Cameras` of a list of image paths. `examples/` has such
functions for [Pi3X](https://github.com/yyfz/Pi3), [VGGT-Ω](https://github.com/facebookresearch/vggt-omega)
and [DVLT](https://github.com/nv-tlabs/dvlt); install the model first (see the header of each file).

| Option | Meaning |
|---|---|
| `--camera-model` | COLMAP camera model to refine, e.g. `PINHOLE`, `SIMPLE_RADIAL`, `OPENCV`, `OPENCV_FISHEYE` (default: that of the initial cameras) |
| `--camera-sharing` | `image` (one camera per image, the default), `size` (one per image size), `single`, `exif` (one per camera body, lens and focal length) |
| `--fixed-intrinsics` | keep the intrinsics of the COLMAP model in `--init` fixed |
| `--preset` | `photos` (default) or `video` (one camera, principal point fixed, frames chunked in name order) |
| `--matcher` | `loma` (default) or `vismatch:<name>` |
| `--layout` | how more than 60 images are split into feed-forward chunks: `retrieval`, `sequence` or `sessions` |
| `--config` | a YAML, TOML or JSON file with options; `keystone --print-config` prints all of them |
| `--set` | any option, e.g. `--set refinement.num_rounds=3` |

## Python

```python
import keystone

result = keystone.reconstruct("path/to/images", init="path/to/sparse/0", config={"refinement": {"camera_model": "OPENCV"}})
result.write("out/sparse")            # COLMAP model
cameras = result.cameras              # keystone.Cameras: refined poses and pycolmap cameras
reconstruction = result.reconstruction  # pycolmap.Reconstruction
```

### Initial cameras

```python
# From arrays, e.g. the output of a feed-forward model. Poses as world-to-camera (COLMAP, VGGT) ...
cameras = keystone.Cameras(names, cam_from_world=poses, K=K)
# ... or camera-to-world (Pi3, DUSt3R, DVLT); axes="opengl" for NeRF-style poses.
cameras = keystone.Cameras(names, world_from_cam=poses, K=K)
# With distortion: one pycolmap.Camera per image (or one for all); fixed=True keeps them fixed.
cameras = keystone.Cameras(names, cam_from_world=poses, cameras=colmap_cameras, fixed=True)
# From a COLMAP model.
cameras = keystone.Cameras.from_colmap("path/to/sparse/0")
```

Poses are (N, 3, 4) or (N, 4, 4); `K` is (N, 3, 3) or (3, 3) in the pixels of the original images, with
(0, 0) at the top-left corner of the image. Images with NaN poses are registered during the refinement.

A model whose input is too small for all images can be run in chunks: give `reconstruct` a function of
image paths as `init`, or call `keystone.predict_in_chunks(predict, image_paths)`. The chunks overlap and are
placed in one frame before the refinement.

### Matches

LoMa is the default. Any other matcher plugs in as an object with `extract(path)` and
`match(features1, features2)`, or with `match_pair(path1, path2)` for matchers that work on pairs:

```python
matches = keystone.match_images(image_paths, pairs, matcher=my_matcher)
matches = keystone.Matches.from_named(keypoints, pair_matches, image_sizes="path/to/images")  # your own
result = keystone.refine(cameras, matches, camera_model="OPENCV", camera_sharing="size")
```

Keypoints are in original pixels, with (0, 0) at the top-left corner of the image (COLMAP's convention).

### Options

```python
config = keystone.Config.load("my.yaml", preset="video")   # or .toml / .json, or Config.from_dict({...})
result = keystone.refine(cameras, matches, config.refinement)
```

Unknown keys are errors, with the closest valid name. `keystone --print-config` lists every option with its
default.

## Camera models

All COLMAP camera models except `EQUIRECTANGULAR` can be refined (`keystone.CAMERA_MODELS`). Initial
cameras are converted to the chosen model: a pinhole camera becomes the model with zero distortion, and
fisheye models start from a fit to the initial camera over the image.

`keystone.undistort_images` writes undistorted images and their pinhole cameras: useful for running a
feed-forward model on undistorted images while matching and refining on the original ones
(`examples/litecalib_pi3x.py`).

Models with tangential or thin-prism terms (`OPENCV`, `FULL_OPENCV`, `THIN_PRISM_FISHEYE`,
`RAD_TAN_THIN_PRISM_FISHEYE`) trade these terms off against the principal point and the rotations when the
scene constrains them weakly; keep the principal point fixed (`refine_principal_point: false`) when it is
known to be near the image center.

## How it works

1. **Verification.** Every matched pair is verified with RANSAC (PoseLib), and the inliers are linked
   into tracks.
2. **Refinement.** Five rounds triangulate the tracks at the current cameras and run bundle adjustment
   with outlier filtering (COLMAP). Images without an initial camera are registered against the 3D
   points after the first round.
3. **Chunks.** A scene too large for one feed-forward pass is predicted in overlapping chunks from two or
   three partitions of its images. The chunks are placed in one frame by similarity transformations
   estimated jointly from the cameras they share.

The [paper](https://arxiv.org/abs/2611.39121) gives the details and the results.

## Citation

```bibtex
@article{aung2026keystone,
  title   = {Keystone: Proper Refinement Matters More Than Accurate SfM Initialization},
  author  = {Sithu Aung and Viktor Kocur and Yaqing Ding and Torsten Sattler and Zuzana Kukelova},
  journal = {arXiv preprint arXiv:2611.39121},
  year    = {2026}
}
```

## License

The code is released under the [MIT license](LICENSE). The models in `examples/` have their own licenses;
the weights of Pi3X, DVLT and VGGT-Ω are for non-commercial use only.

Keystone builds on [COLMAP](https://github.com/colmap/colmap), [PoseLib](https://github.com/PoseLib/PoseLib),
[LoMa](https://github.com/davnords/LoMa) and [MegaLoc](https://github.com/gmberton/MegaLoc).
