"""LaMAR: the iOS images of the map sessions of HGE and LIN (paper/configs/lamar.yaml).

Request the dataset (https://lamar.ethz.ch/lamar/) and download the benchmark release of the scenes, so that
<input>/<scene>/sessions/map holds sensors.txt, trajectories.txt, images.txt and raw_data/, then

    python paper/preprocess/lamar.py --input /path/to/lamar/benchmark --output data/lamar

The images are copied unchanged to <output>/<scene>/images/<session>_<timestamp>.jpg; every map session is one
recording, with its frames in time order. Each image has its own PINHOLE camera and the pose of the map
trajectory.
"""

import argparse
from pathlib import Path
from shutil import copy2

import pycolmap

from common import write_ground_truth


def read_rows(path):
    """Comma-separated rows of a capture file, without comment lines."""
    with open(path) as file:
        return [[value.strip() for value in line.split(",")] for line in file if line.strip() and line[0] != "#"]


def preprocess_scene(map_dir, output_dir):
    # sensor_id, name, sensor_type, model, width, height, parameters
    sensors = {row[0]: row[3:] for row in read_rows(map_dir / "sensors.txt") if row[0].startswith("ios_")}
    # timestamp, device_id, qw, qx, qy, qz, tx, ty, tz: device to world. A phone image is its own device.
    poses = {(row[0], row[1]): [float(value) for value in row[2:9]]
             for row in read_rows(map_dir / "trajectories.txt") if row[1].startswith("ios_")}
    frames = []  # timestamp, sensor_id, image_path
    for timestamp, sensor, path in read_rows(map_dir / "images.txt"):
        if sensor.startswith("ios_"):
            frames.append((Path(path).parts[0], int(timestamp), sensor, path))
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    cameras, images = {}, []
    for image_id, (session, timestamp, sensor, path) in enumerate(sorted(frames), start=1):
        name = f"{session}_{timestamp}.jpg"
        copy2(map_dir / "raw_data" / path, output_dir / "images" / name)
        model, width, height, *params = sensors[sensor]
        cameras[image_id] = pycolmap.Camera(camera_id=image_id, model=model, width=int(width), height=int(height),
                                            params=[float(value) for value in params])
        qw, qx, qy, qz, *translation = poses[str(timestamp), sensor]
        world_from_camera = pycolmap.Rigid3d(pycolmap.Rotation3d([qx, qy, qz, qw]), translation)
        images.append((image_id, name, image_id, world_from_camera.inverse()))
    write_ground_truth(output_dir, cameras, images)
    print(f"{output_dir.name}: {len(images)} images of {len({frame[0] for frame in frames})} sessions")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="Folder with <scene>/sessions/map")
    parser.add_argument("--output", required=True, type=Path, help="Dataset root, e.g. data/lamar")
    parser.add_argument("--scenes", nargs="+", default=["HGE", "LIN"])
    args = parser.parse_args()
    for scene in args.scenes:
        preprocess_scene(args.input / scene / "sessions" / "map", args.output / scene)


if __name__ == "__main__":
    main()
