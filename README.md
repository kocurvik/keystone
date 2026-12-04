# Keystone

**Keystone: Proper Refinement Matters More Than Accurate SfM Initialization**<br>
Sithu Aung, Viktor Kocur, Yaqing Ding, Torsten Sattler, Zuzana Kukelova

[Paper](https://arxiv.org/abs/2611.39121) | [Project page](https://keystone-refine.github.io/)

Keystone refines the cameras of an existing reconstruction. It takes initial poses and intrinsics from
any source (a feed-forward model such as [Pi3X](https://github.com/yyfz/Pi3), [DVLT](https://github.com/nv-tlabs/dvlt),
[VGGT-Ω](https://github.com/facebookresearch/vggt-omega) or [VGGT-μ](https://github.com/davnords/vggt-mu), or the COLMAP model of another method),
matches the images, and runs rounds of triangulation and bundle adjustment. Only the cameras of the
initialization are used, not its depth or points. Videos and large image collections are predicted in
overlapping chunks, which are aligned before the refinement.

## Installation

```bash
conda create -n keystone python=3.12
conda activate keystone
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

This installs the refinement and the matcher. Add the feed-forward models you want to start from:

```bash
pip install git+https://github.com/yyfz/Pi3.git --no-deps                      # pi3x
pip install git+https://github.com/facebookresearch/vggt-omega.git --no-deps   # vggt_omega
pip install git+https://github.com/davnords/vggt-mu.git --no-deps              # vggt_mu
pip install git+https://github.com/nv-tlabs/dvlt.git --no-deps                 # dvlt
pip install hydra-core omegaconf pydantic open3d plotly                        # needed by dvlt
```

All weights download on first use, except VGGT-Ω: request access on its
[model page](https://huggingface.co/facebook/VGGT-Omega) and save `vggt_omega_1b_512.pt` in `checkpoints/`.
The models and the matching need a GPU; the refinement runs on the CPU.

## Your own images

```bash
python demo.py --images path/to/images --output path/to/output --init pi3x
```

This predicts the initial cameras, matches the images, refines the cameras and writes a COLMAP model to
`path/to/output/sparse`. `--init` is `pi3x`, `dvlt`, `vggt_omega`, `vggt_mu`, or the path of a COLMAP model of the
same images from any other method (for example `--init path/to/sparse/0`).

| Option | Meaning |
|---|---|
| `--shared-camera` | all images of one size come from one camera (default: one camera per image) |
| `--fix-principal-point` | with `--shared-camera`: keep the principal point fixed; use it for videos in which the camera mostly moves forward |
| `--camera-model` | `PINHOLE` (default), `SIMPLE_PINHOLE` or `RADIAL` (two distortion coefficients) |
| `--calibrated` | keep the intrinsics of the COLMAP model in `--init` fixed |
| `--layout` | how more than 60 images are split into chunks: `retrieval` (unordered photos, the default), `sequence` (one video, frames in name order) or `sessions` (several videos, images named `<session>_<timestamp>.<ext>`) |

The initial cameras and the matches are kept in the output folder and reused when the script runs again.

## Reproducing the paper

### 1. Data

A dataset is a folder of scenes, each with its images and a COLMAP model of the ground-truth cameras:

```
data/eth3d/<scene>/images/
data/eth3d/<scene>/colmap_gt/
```

The scripts in `preprocess/` build these folders from the public downloads. The header of each script
names the archives to download and the command to run, for example

```bash
python preprocess/eth3d.py --input /path/to/eth3d_undistorted --output data/eth3d
```

| Dataset | Configs | Download | Script |
|---|---|---|---|
| ETH3D | `eth3d`, `eth3d_distorted` | [eth3d.net](https://www.eth3d.net/datasets), high-res multi-view, undistorted and distorted JPG images | `eth3d.py` |
| IMC2021 | `imc2021_5`, `imc2021_10`, `imc2021_25` | [IMC 2021](https://www.cs.ubc.ca/research/image-matching-challenge/2021/data/), Phototourism validation set | `imc2021.py` |
| SMERF | `smerf` | [SMERF](https://smerf-3d.github.io), Zip-NeRF (undistorted) scenes | `smerf.py` |
| RD-Bench | `rd_bench` | RD Benchmark linked from [rdnet](https://github.com/kocurvik/rdnet), Rotunda scene | `rd_bench.py` |
| ETH3D-SLAM | `eth3d_slam2` | [eth3d.net](https://www.eth3d.net/slam_datasets), training sequences (mono) | `eth3d_slam2.py` |
| Aachen | `aachen_db`, `aachen_seq` | [Aachen Day-Night v1.1](https://www.visuallocalization.net/datasets/) | `aachen.py` |
| LaMAR | `lamar` | [LaMAR](https://lamar.ethz.ch/lamar/), scenes HGE and LIN (access on request) | `lamar.py` |

### 2. Run

```bash
bash reproduce.sh eth3d pi3x pi3x_calib dvlt vggt_omega vggt_mu
```

runs all stages of one dataset (a config in `configs/`) for the given initializations and prints the
scores before and after the refinement. `pi3x_calib` is Pi3X conditioned on the ground-truth intrinsics,
which the refinement then keeps fixed. The stages can also be run one by one; finished scenes are skipped.

```bash
python run_matching.py   -c configs/eth3d.yaml                # LoMa matches, once per dataset
python run_ff.py         -c configs/eth3d.yaml --model pi3x   # initial cameras
python run_refinement.py -c configs/eth3d.yaml --model pi3x   # Keystone
python evaluate.py       -c configs/eth3d.yaml --model pi3x --refined   # without --refined: the initial cameras
```

To refine the reconstructions of another method, convert its COLMAP models (`<models>/<scene>/sparse/<k>`)
and use the chosen name as the model:

```bash
python convert_colmap_model.py -c configs/eth3d.yaml --models /path/to/models --name colmap
python run_refinement.py       -c configs/eth3d.yaml --model colmap
```

### 3. Expected results

Pose AUC of this code, initial cameras → after Keystone, as the mean over the scenes of a dataset:

| Dataset | AUC | Pi3X | Pi3X-Calib | DVLT | VGGT-Ω | VGGT-μ |
|---|---|---|---|---|---|---|
| ETH3D | @3° | 44.3 → 90.4 | 50.7 → 93.0 | 50.9 → 92.4 | 54.9 → 92.6 | 34.0 → 92.1 |
| ETH3D, distorted | @3° | 26.1 → 89.9 | 39.4 → 91.1 | 29.8 → 92.5 | 33.4 → 92.1 | 23.0 → 92.1 |
| RD-Bench | @3° | 6.4 → 82.3 | 4.2 → 87.9 | 10.6 → 57.1 | 1.9 → 83.6 | 18.7 → 83.2 |
| IMC2021, 5 images | @5° | 55.4 → 62.5 | 68.2 → 84.9 | 42.8 → 61.0 | 49.0 → 62.5 | 35.0 → 62.4 |
| IMC2021, 10 images | @5° | 56.6 → 70.8 | 68.2 → 88.3 | 46.9 → 69.4 | 50.0 → 70.9 | 33.1 → 71.0 |
| IMC2021, 25 images | @5° | 58.0 → 75.5 | 69.4 → 90.7 | 50.2 → 73.7 | 50.5 → 75.7 | 34.3 → 75.8 |
| SMERF, minimal | @5° | 21.5 → 48.8 | 22.1 → 46.4 | 20.0 → 51.3 | 23.7 → 55.1 | 12.5 → 29.2 |
| SMERF, low | @5° | 23.8 → 82.2 | 22.4 → 82.1 | 31.9 → 86.1 | 33.3 → 87.1 | 11.4 → 41.2 |
| SMERF, medium | @5° | 27.6 → 87.2 | 26.9 → 87.5 | 38.2 → 92.8 | 38.5 → 92.5 | 15.4 → 43.9 |
| SMERF, high | @5° | 31.3 → 93.5 | 30.2 → 93.6 | 43.4 → 95.1 | 41.3 → 92.7 | 21.8 → 60.4 |
| ETH3D-SLAM | @3° | 6.3 → 71.0 | – | 7.3 → 73.7 | 10.1 → 71.8 | 4.3 → 61.3 |
| Aachen sequences | @10° | 70.7 → 82.2 | 75.8 → 88.1 | 66.0 → 85.0 | 70.6 → 85.5 | 44.8 → 61.4 |
| Aachen DB | @10° | 34.7 → 43.7 | – | 26.2 → 36.7 | 23.8 → 30.3 | – |

Runs differ slightly between GPUs and library versions, most at the tightest thresholds. On Aachen DB the
chunk alignment leaves some images without an initial camera (4%, 5% and 21% of them for Pi3X, DVLT and
VGGT-Ω); the refinement registers them, and the initial scores count them as failures. VGGT-μ predicts
every video in one pass (the `*_one_pass` configs below), the other models in chunks; it was not run on
Aachen DB.

<details>
<summary>All thresholds and recall</summary>

Recall counts the cameras within the given distance of the ground truth after a similarity alignment.

| Dataset | Metric | Cameras | Pi3X | Pi3X-Calib | DVLT | VGGT-Ω | VGGT-μ |
|---|---|---|---|---|---|---|---|
| ETH3D | AUC@1°/3°/5° | initial | 15.8 / 44.3 / 57.1 | 21.9 / 50.7 / 61.6 | 17.1 / 50.9 / 65.6 | 21.4 / 54.9 / 68.7 | 8.3 / 34.0 / 48.4 |
|  |  | + Keystone | 78.7 / 90.4 / 93.1 | 83.5 / 93.0 / 95.1 | 80.3 / 92.4 / 95.3 | 80.4 / 92.6 / 95.5 | 79.7 / 92.1 / 95.0 |
| ETH3D | Recall@5 cm/10 cm/25 cm | initial | 53.6 / 75.5 / 87.7 | 60.7 / 76.9 / 86.3 | 66.3 / 84.9 / 93.5 | 72.6 / 89.6 / 95.7 | 42.4 / 64.1 / 83.3 |
|  |  | + Keystone | 98.1 / 98.1 / 98.4 | 99.0 / 99.0 / 99.2 | 99.7 / 99.7 / 100.0 | 99.7 / 99.7 / 100.0 | 96.7 / 98.1 / 99.4 |
| ETH3D, distorted | AUC@1°/3°/5° | initial | 3.9 / 26.1 / 41.9 | 9.9 / 39.4 / 53.5 | 5.2 / 29.8 / 47.3 | 5.9 / 33.4 / 51.3 | 3.1 / 23.0 / 38.8 |
|  |  | + Keystone | 77.3 / 89.9 / 92.7 | 79.3 / 91.1 / 93.8 | 79.8 / 92.5 / 95.3 | 78.9 / 92.1 / 95.1 | 79.1 / 92.1 / 95.0 |
| ETH3D, distorted | Recall@5 cm/10 cm/25 cm | initial | 32.1 / 53.9 / 76.1 | 51.7 / 72.2 / 84.9 | 40.8 / 59.6 / 75.6 | 41.2 / 68.5 / 84.8 | 31.9 / 52.9 / 75.1 |
|  |  | + Keystone | 98.1 / 98.1 / 98.4 | 98.5 / 98.6 / 98.8 | 99.7 / 99.7 / 100.0 | 99.7 / 99.7 / 100.0 | 99.6 / 99.6 / 99.9 |
| RD-Bench | AUC@1°/3°/5° | initial | 0.2 / 6.4 / 24.0 | 0.1 / 4.2 / 16.7 | 0.8 / 10.6 / 27.0 | 0.0 / 1.9 / 8.4 | 0.6 / 18.7 / 42.6 |
|  |  | + Keystone | 52.6 / 82.3 / 89.1 | 64.9 / 87.9 / 92.7 | 16.7 / 57.1 / 73.6 | 56.3 / 83.6 / 89.9 | 55.4 / 83.2 / 89.6 |
| IMC2021, 5 images | AUC@3°/5°/10° | initial | 41.0 / 55.4 / 71.7 | 54.8 / 68.2 / 81.3 | 27.7 / 42.8 / 62.0 | 34.3 / 49.0 / 66.9 | 21.6 / 35.0 / 53.8 |
|  |  | + Keystone | 49.3 / 62.5 / 76.8 | 77.2 / 84.9 / 91.8 | 47.4 / 61.0 / 75.7 | 49.4 / 62.5 / 76.8 | 49.2 / 62.4 / 76.7 |
| IMC2021, 10 images | AUC@3°/5°/10° | initial | 42.1 / 56.6 / 72.4 | 54.9 / 68.2 / 81.2 | 31.9 / 46.9 / 65.1 | 35.0 / 50.0 / 67.5 | 20.2 / 33.1 / 51.6 |
|  |  | + Keystone | 59.2 / 70.8 / 82.4 | 82.0 / 88.3 / 93.7 | 57.2 / 69.4 / 81.7 | 59.4 / 70.9 / 82.5 | 59.4 / 71.0 / 82.6 |
| IMC2021, 25 images | AUC@3°/5°/10° | initial | 43.8 / 58.0 / 73.5 | 56.6 / 69.4 / 81.9 | 35.4 / 50.2 / 67.8 | 35.4 / 50.5 / 68.1 | 20.9 / 34.3 / 53.2 |
|  |  | + Keystone | 65.8 / 75.5 / 85.3 | 85.8 / 90.7 / 94.9 | 63.1 / 73.7 / 84.3 | 66.1 / 75.7 / 85.4 | 66.1 / 75.8 / 85.5 |
| SMERF, minimal | AUC@1°/5°/20° | initial | 0.7 / 21.5 / 57.0 | 0.8 / 22.1 / 57.6 | 0.3 / 20.0 / 61.4 | 0.6 / 23.7 / 65.8 | 0.4 / 12.5 / 32.4 |
|  |  | + Keystone | 22.1 / 48.8 / 67.3 | 21.3 / 46.4 / 63.6 | 23.6 / 51.3 / 70.4 | 25.7 / 55.1 / 74.8 | 15.0 / 29.2 / 40.0 |
| SMERF, low | AUC@1°/5°/20° | initial | 0.5 / 23.8 / 64.5 | 0.5 / 22.4 / 63.6 | 0.7 / 31.9 / 74.6 | 1.2 / 33.3 / 74.2 | 0.4 / 11.4 / 32.4 |
|  |  | + Keystone | 59.5 / 82.2 / 88.8 | 58.7 / 82.1 / 89.1 | 58.9 / 86.1 / 93.3 | 60.9 / 87.1 / 93.8 | 27.8 / 41.2 / 48.1 |
| SMERF, medium | AUC@1°/5°/20° | initial | 0.7 / 27.6 / 69.1 | 0.7 / 26.9 / 68.6 | 1.2 / 38.2 / 79.2 | 1.7 / 38.5 / 78.9 | 0.7 / 15.4 / 34.9 |
|  |  | + Keystone | 68.0 / 87.2 / 92.5 | 69.3 / 87.5 / 92.0 | 72.2 / 92.8 / 97.3 | 69.8 / 92.5 / 97.7 | 33.1 / 43.9 / 49.1 |
| SMERF, high | AUC@1°/5°/20° | initial | 0.9 / 31.3 / 72.7 | 1.0 / 30.2 / 70.3 | 1.9 / 43.4 / 82.4 | 2.1 / 41.3 / 79.1 | 1.3 / 21.8 / 44.9 |
|  |  | + Keystone | 79.0 / 93.5 / 96.7 | 80.1 / 93.6 / 96.6 | 79.6 / 95.1 / 98.4 | 78.6 / 92.7 / 95.7 | 49.8 / 60.4 / 63.1 |
| ETH3D-SLAM | AUC@1°/3°/5° | initial | 0.2 / 6.3 / 18.2 | – | 0.3 / 7.3 / 20.5 | 0.4 / 10.1 / 24.3 | 0.1 / 4.3 / 12.9 |
|  |  | + Keystone | 46.7 / 71.0 / 78.1 | – | 49.2 / 73.7 / 80.9 | 48.1 / 71.8 / 79.0 | 39.9 / 61.3 / 67.8 |
| ETH3D-SLAM | Recall@5 cm/10 cm/25 cm | initial | 28.2 / 33.5 / 35.6 | – | 29.8 / 35.0 / 36.9 | 37.6 / 47.3 / 51.8 | 25.8 / 32.6 / 34.8 |
|  |  | + Keystone | 90.6 / 92.5 / 93.2 | – | 93.8 / 94.4 / 95.3 | 92.5 / 93.6 / 94.0 | 82.7 / 83.9 / 84.1 |
| Aachen sequences | AUC@3°/10°/30° | initial | 40.3 / 70.7 / 87.1 | 45.3 / 75.8 / 90.2 | 32.2 / 66.0 / 85.5 | 39.9 / 70.6 / 88.0 | 22.4 / 44.8 / 59.8 |
|  |  | + Keystone | 66.7 / 82.2 / 92.0 | 70.9 / 88.1 / 95.2 | 68.8 / 85.0 / 91.5 | 68.4 / 85.5 / 94.0 | 50.9 / 61.4 / 67.3 |
| Aachen sequences | Recall@50 cm/1 m/2 m | initial | 54.8 / 61.8 / 72.0 | 59.8 / 64.9 / 72.9 | 54.7 / 61.2 / 67.4 | 60.7 / 69.8 / 77.1 | 40.8 / 52.1 / 59.9 |
|  |  | + Keystone | 83.3 / 85.2 / 85.7 | 84.2 / 86.1 / 88.8 | 86.1 / 87.7 / 87.9 | 83.9 / 87.9 / 88.8 | 71.6 / 72.8 / 73.3 |
| Aachen DB | AUC@3°/10°/30° | initial | 13.6 / 34.7 / 50.7 | – | 7.8 / 26.2 / 44.3 | 10.4 / 23.8 / 32.1 | – |
|  |  | + Keystone | 28.6 / 43.7 / 56.9 | – | 24.0 / 36.7 / 50.8 | 21.1 / 30.3 / 36.6 | – |
| Aachen DB | Recall@50 cm/1 m/2 m | initial | 8.4 / 13.0 / 18.0 | – | 9.1 / 15.2 / 20.2 | 14.6 / 27.8 / 42.0 | – |
|  |  | + Keystone | 29.0 / 32.4 / 38.4 | – | 32.5 / 35.7 / 38.5 | 23.6 / 31.0 / 45.8 | – |

</details>

#### Videos in chunks or in one pass

The videos above are predicted in chunks of 60 frames. Predicting each whole video in one pass instead,
and refining with the same matches, gives:

| Dataset | Metric | Model | Cameras | Chunks of 60 | One pass |
|---|---|---|---|---|---|
| ETH3D-SLAM | AUC@1°/3°/5° | DVLT | initial | 0.3 / 7.3 / 20.5 | 0.3 / 8.6 / 22.9 |
|  |  |  | + Keystone | 49.2 / 73.7 / 80.9 | 49.8 / 75.4 / 82.9 |
|  |  | VGGT-Ω | initial | 0.4 / 10.1 / 24.3 | 0.5 / 11.6 / 26.5 |
|  |  |  | + Keystone | 48.1 / 71.8 / 79.0 | 47.5 / 73.2 / 81.4 |
| Aachen sequences | AUC@3°/10°/30° | DVLT | initial | 32.2 / 66.0 / 85.5 | 24.0 / 47.8 / 66.1 |
|  |  |  | + Keystone | 68.8 / 85.0 / 91.5 | 54.3 / 66.8 / 76.2 |
|  |  | VGGT-Ω | initial | 39.9 / 70.6 / 88.0 | 28.6 / 50.8 / 67.5 |
|  |  |  | + Keystone | 68.4 / 85.5 / 94.0 | 54.5 / 67.1 / 77.9 |

One pass is about as good on ETH3D-SLAM, where most videos have fewer than 200 frames, but falls behind
on long videos: on the Aachen videos of 203, 494 and 1,044 frames the refined AUC@3° drops by 18 to 58
points, and on the ETH3D-SLAM videos of 400 frames or more it is lower too. Pi3X fails in one pass on
videos of about 900 frames or more, so it has no row. VGGT-μ handles every video in one pass; its rows
in the tables above are one-pass runs.

The configs `eth3d_slam2_one_pass` and `aachen_seq_one_pass` run one pass. They reuse the matches of the
chunked run, so run the chunked config first and link its matches into the one-pass folder; without the
link, the matching would cover all pairs of every video instead:

```bash
mkdir -p results/aachen_seq_one_pass
ln -s ../aachen_seq/aachen_seq_matches.h5 results/aachen_seq_one_pass/
bash reproduce.sh aachen_seq_one_pass dvlt vggt_omega vggt_mu
```

## Configuration

Each dataset has one YAML file in `configs/`:

| Key | Meaning |
|---|---|
| `root`, `output` | dataset folder and folder for the results |
| `scenes` | list of scenes to run; `null` for all |
| `camera_model` | `PINHOLE`, `SIMPLE_PINHOLE` or `RADIAL` |
| `shared_camera` | `true`: one camera per image size in a scene; `false`: one camera per image |
| `refine_principal_point` | optional; by default the principal point is refined for a shared camera and fixed otherwise |
| `chunk_layout` | how scenes with more than `chunk_size` images are split: `sequence` (one video), `sessions` (several recordings, images named `<session>_<timestamp>.<ext>`) or `retrieval` (unordered images) |
| `chunk_size` | images per feed-forward pass |
| `retrieval_neighbors` | retrieved images matched with every image, in addition to the pairs inside a chunk |
| `auc_thresholds`, `absolute_thresholds` | evaluation thresholds: degrees, and (meters, degrees) pairs |

The results of a dataset are written to its `output` folder:

| File | Content |
|---|---|
| `<dataset>_<model>.h5` | initial cameras |
| `<dataset>_matches.h5` | keypoints and matches |
| `<dataset>_retrieval.h5` | MegaLoc descriptors (chunked scenes only) |
| `<dataset>_<model>_refined.h5` | refined cameras |
| `<dataset>_<model>_refined/<scene>/` | refined COLMAP model (cameras, images, points) |

`keystone/io.py` describes the HDF5 files.

## Python

```python
import h5py
from keystone.refinement import refine_scene

with h5py.File("results/eth3d/eth3d_pi3x.h5") as cameras, h5py.File("results/eth3d/eth3d_matches.h5") as matches:
    reconstruction, report = refine_scene(cameras["scenes/courtyard"], matches["scenes/courtyard"],
                                          camera_model="PINHOLE", shared_camera=True)
reconstruction.write_binary("courtyard_model")  # a pycolmap.Reconstruction
```

## How it works

1. **Verification.** Every matched pair is verified with RANSAC (PoseLib), and the inliers are linked
   into tracks.
2. **Refinement.** Five rounds triangulate the tracks at the current cameras and run bundle adjustment
   with outlier filtering (pycolmap). Images without an initial camera are registered against the 3D
   points after the first round.
3. **Chunks.** A scene too large for one feed-forward pass is predicted in overlapping chunks from two or
   three partitions of its images. The chunks are placed in one frame by similarity transformations
   estimated jointly from the cameras they share.

The method is in `keystone/refinement.py`, with its settings as constants at the top of the file; the
chunks are in `keystone/chunking.py` and `keystone/alignment.py`. The [paper](https://arxiv.org/abs/2611.39121) gives the details.

## Citation

```bibtex
@article{aung2026keystone,
  title   = {Keystone: Proper Refinement Matters More Than Accurate SfM Initialization},
  author  = {Aung, Sithu and Kocur, Viktor and Ding, Yaqing and Sattler, Torsten and Kukelova, Zuzana},
  journal = {arXiv preprint arXiv:2611.39121},
  year    = {2026}
}
```

## License

The code is released under the [MIT license](LICENSE). The models it runs have their own licenses; the
weights of [Pi3X](https://github.com/yyfz/Pi3), [DVLT](https://github.com/nv-tlabs/dvlt) and
[VGGT-Ω](https://github.com/facebookresearch/vggt-omega) are for non-commercial use only;
[VGGT-μ](https://github.com/davnords/vggt-mu) is released under the MIT license. The SMERF image collections in
`preprocess/smerf_collections` come from [MP-SfM](https://github.com/cvg/mpsfm) (Apache-2.0).

Keystone builds on [COLMAP](https://github.com/colmap/colmap), [PoseLib](https://github.com/PoseLib/PoseLib),
[LoMa](https://github.com/davnords/LoMa) and [MegaLoc](https://github.com/gmberton/MegaLoc).
