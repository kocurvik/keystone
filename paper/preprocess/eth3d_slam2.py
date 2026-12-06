"""ETH3D-SLAM keyframes: 55 monocular training sequences (paper/configs/eth3d_slam2.yaml).

Download the training sequences (https://www.eth3d.net/slam_datasets, "mono" archives), so that <input>/<scene>
holds rgb/, groundtruth.txt and calibration.txt, then

    python paper/preprocess/eth3d_slam2.py --input /path/to/eth3d_slam/training --output data/eth3d_slam2

A frame is kept once the camera has moved 5 cm or turned 5 degrees since the last kept frame, measured on the
ground truth; frames without ground truth are never kept. This keeps 13,831 frames (17 to 885 per sequence).
The frames are copied unchanged and named by their timestamp, so the name order is the time order.
"""

import argparse
from pathlib import Path
from shutil import copy2

import numpy as np
from PIL import Image
import pycolmap

from common import write_ground_truth


# The training sequences with public ground truth, without the six dark ones.
SCENES = (
    "cables_1", "cables_2", "cables_3", "camera_shake_1", "camera_shake_2", "camera_shake_3", "ceiling_1", "ceiling_2",
    "desk_3", "desk_changing_1", "einstein_1", "einstein_2", "einstein_flashlight", "einstein_global_light_changes_1",
    "einstein_global_light_changes_2", "einstein_global_light_changes_3", "kidnap_1", "large_loop_1", "mannequin_1",
    "mannequin_3", "mannequin_4", "mannequin_5", "mannequin_7", "mannequin_face_1", "mannequin_face_2",
    "mannequin_face_3", "mannequin_head", "motion_1", "planar_2", "planar_3", "plant_1", "plant_2", "plant_3", "plant_4",
    "plant_5", "plant_scene_1", "plant_scene_2", "plant_scene_3", "reflective_1", "repetitive", "sfm_bench", "sfm_garden",
    "sfm_house_loop", "sfm_lab_room_1", "sfm_lab_room_2", "sofa_1", "sofa_2", "sofa_3", "sofa_4", "sofa_shake", "table_3",
    "table_4", "table_7", "vicon_light_1", "vicon_light_2",
)
MIN_TRANSLATION = 0.05  # Meters.
MIN_ROTATION = 5.0  # Degrees.


def frame_poses(scene_dir, frames):
    """World-from-camera pose per frame, interpolated between ground-truth rows; None without ground truth.

    As in ETH3D's evaluation, a frame has ground truth only inside a bracket of rows no wider than 1/75 s
    (motion capture) or 1/11.25 s (the sfm_ sequences).
    """
    rows = np.loadtxt(scene_dir / "groundtruth.txt", comments="#", ndmin=2)  # timestamp tx ty tz qx qy qz qw
    times = rows[:, 0]
    poses = [pycolmap.Rigid3d(pycolmap.Rotation3d(row[4:8]), row[1:4]) for row in rows]
    max_gap = 1 / 11.25 if scene_dir.name.startswith("sfm_") else 1 / 75
    result = []
    for frame in frames:
        time = float(frame.stem)
        after = int(np.searchsorted(times, time, side="right"))
        if after == 0 or after == len(times) or times[after] - times[after - 1] > max_gap:
            result.append(None)
            continue
        fraction = (time - times[after - 1]) / (times[after] - times[after - 1])
        result.append(pycolmap.Rigid3d.interpolate(poses[after - 1], poses[after], fraction))
    return result


def select_keyframes(poses):
    """Indices of the kept frames: the first with ground truth, then each that moved or turned enough."""
    kept = []
    for index, pose in enumerate(poses):
        if pose is None:
            continue
        if kept:
            last = poses[kept[-1]]
            if (np.linalg.norm(pose.translation - last.translation) < MIN_TRANSLATION
                    and np.degrees((last.rotation.inverse() * pose.rotation).angle()) < MIN_ROTATION):
                continue
        kept.append(index)
    return kept


def preprocess_scene(input_dir, output_dir):
    frames = sorted((input_dir / "rgb").glob("*.png"), key=lambda path: float(path.stem))
    poses = frame_poses(input_dir, frames)
    with Image.open(frames[0]) as image:
        width, height = image.size
    # ETH3D places pixel (0, 0) at the center of the top-left pixel, COLMAP at its corner.
    fx, fy, cx, cy = np.loadtxt(input_dir / "calibration.txt")
    camera = pycolmap.Camera(camera_id=1, model="PINHOLE", width=width, height=height, params=[fx, fy, cx + .5, cy + .5])
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    images = []
    for image_id, index in enumerate(select_keyframes(poses), start=1):
        copy2(frames[index], output_dir / "images" / frames[index].name)
        images.append((image_id, frames[index].name, 1, poses[index].inverse()))
    write_ground_truth(output_dir, {1: camera}, images)
    print(f"{input_dir.name}: kept {len(images)} of {len(frames)} frames")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="Folder with the extracted training sequences")
    parser.add_argument("--output", required=True, type=Path, help="Dataset root, e.g. data/eth3d_slam2")
    args = parser.parse_args()
    for scene in SCENES:
        preprocess_scene(args.input / scene, args.output / scene)


if __name__ == "__main__":
    main()
