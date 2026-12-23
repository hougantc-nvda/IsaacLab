# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play a captured Lab episode directly into OVStage and verify world transforms without starting a simulator."""

import argparse
import csv
import json
import os
import subprocess
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path


@contextmanager
def video_encoder(filename, rate, resolution):
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        "{}x{}".format(*resolution),
        "-r",
        str(rate),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(filename),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        yield encoder.stdin
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError(f"ffmpeg could not encode {filename}")


def play(directory, episode, verify, *, sensors, frame_log=None, camera_layer=None):
    from isaaclab_ov.motion_playback import PlaybackCamera, RigidMotionPlayback, steps_at_rate

    outputs = [Path(spec["video"]).resolve() for spec in sensors.values()]
    if frame_log:
        outputs.append(frame_log.resolve())
    if len(set(outputs)) != len(outputs) or any(path.exists() for path in outputs):
        raise ValueError("Each output needs a unique, unused filename.")
    cameras = {name: PlaybackCamera(**spec["camera"]) for name, spec in sensors.items()}
    with ExitStack() as scratch:
        staged = {
            final: Path(scratch.enter_context(tempfile.TemporaryDirectory(dir=final.parent))) / final.name
            for final in outputs
        }
        with (
            RigidMotionPlayback(directory, episode=episode, cameras=cameras, camera_layer=camera_layer) as playback,
            ExitStack() as stack,
        ):
            schedules = {}
            encoders = {}
            for name, spec in sensors.items():
                rate = spec.get("rate_hz", 1 / (4 * playback.physics_dt))
                for index in steps_at_rate(playback.times, rate, playback.physics_dt):
                    schedules.setdefault(int(index), []).append(name)
                encoders[name] = stack.enter_context(
                    video_encoder(staged[Path(spec["video"]).resolve()], rate, cameras[name].resolution)
                )
            if frame_log:
                log = csv.writer(stack.enter_context(staged[frame_log.resolve()].open("x", newline="")))
                log.writerow(["sensor", "output_frame", "recorded_step", "simulation_time_s"])
            counts = dict.fromkeys(sensors, 0)
            steps = range(len(playback.times)) if verify or not sensors else sorted(schedules)
            max_error = 0.0
            for step in steps:
                playback.advance_to(step)
                if verify:
                    max_error = max(max_error, playback.verify_current())
                for name, image in playback.render(*schedules.get(step, ())).items():
                    encoders[name].write(image.tobytes())
                    if frame_log:
                        log.writerow([name, counts[name], playback.frame_index, playback.simulation_time])
                    counts[name] += 1
        published = []
        try:
            for final, temporary in staged.items():
                os.link(temporary, final)
                published.append(final)
        except OSError:
            for final in published:
                if final.exists() and final.samefile(staged[final]):
                    final.unlink()
            raise
    print(f"Played {len(steps)} recorded steps. Camera frames: {counts}")
    if verify:
        print(f"Max absolute world-matrix component error: {max_error:.6g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--info",
        action="store_true",
        help="Print the recording header and episode TOC without loading the scene or frames",
    )
    parser.add_argument("--episode", default="demo_0")
    parser.add_argument("--verify", action="store_true", help="Read back and verify every body at every recorded tick")
    parser.add_argument(
        "--video", type=Path, help="Encode a single camera to MP4 (defaults to every fourth physics step)"
    )
    parser.add_argument("--rate-hz", type=float, help="Output rate for --video (default: one image every four steps)")
    parser.add_argument(
        "--sensors",
        type=Path,
        help='JSON keyed by sensor name with "camera", "rate_hz", and "video". Video paths are relative to this file.',
    )
    parser.add_argument(
        "--frame-log", type=Path, help="Write the recorded step and simulation time of each output image as CSV"
    )
    parser.add_argument("--camera-layer", type=Path, help="Compose an additional USD camera layer for this playback")
    camera = parser.add_mutually_exclusive_group()
    camera.add_argument("--camera", help="Path of a camera in the captured USD scene")
    camera.add_argument("--eye", type=float, nargs=3, metavar=("X", "Y", "Z"), help="Offline camera position in meters")
    parser.add_argument(
        "--target", type=float, nargs=3, metavar=("X", "Y", "Z"), help="Point the offline camera at XYZ"
    )
    args = parser.parse_args()
    if args.info:
        from isaaclab.utils.datasets import locate_take

        try:
            directory, args.episode, lerobot = locate_take(args.directory, args.episode)
        except ValueError as exc:
            parser.error(str(exc))
        if lerobot:
            print((directory / "simulation/manifest.json").read_text(), end="")
            return
        import h5py

        with h5py.File(directory / "episodes.hdf5", "r") as dataset:
            data = dataset["data"]
            header = json.loads(data.attrs.get("env_args", "{}")).get("recording")
            if header is not None and args.episode in data and "toc" in data[args.episode].attrs:
                header["episode"] = args.episode
                header["toc"] = json.loads(data[args.episode].attrs["toc"])
            elif header is not None and "configuration" in header and args.episode not in data and len(data):
                parser.error(f"Unknown recording episode {args.episode}")
        if header is None:
            parser.exit(1, "This recording predates the capture header.\n")
        print(json.dumps(header, indent=2))
        return
    if (args.eye is None) != (args.target is None):
        parser.error("--eye and --target must be supplied together")
    sensors = {}
    if args.sensors:
        if any(value is not None for value in (args.video, args.camera, args.eye, args.rate_hz)):
            parser.error("--sensors and single-camera options are mutually exclusive")
        sensors = json.loads(args.sensors.read_text())
        for spec in sensors.values():
            spec["video"] = args.sensors.parent / spec["video"]
            if "rate_hz" not in spec:
                parser.error("Each sensor in --sensors needs a rate_hz")
    elif args.video:
        spec = {"camera": {"path": args.camera, "eye": args.eye, "target": args.target}, "video": args.video}
        if args.rate_hz is not None:
            spec["rate_hz"] = args.rate_hz
        sensors["preview"] = spec
    elif args.rate_hz is not None or args.camera or args.eye:
        parser.error("Single-camera options require --video")
    play(
        args.directory,
        args.episode,
        args.verify,
        sensors=sensors,
        frame_log=args.frame_log,
        camera_layer=args.camera_layer,
    )


if __name__ == "__main__":
    main()
