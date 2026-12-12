"""Stream a G1 motion to a headless MuJoCo renderer and FFmpeg."""

import argparse
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from motionrelay.inference.io import read_motion
from motionrelay.robots.g1.constants import G1_JOINT_NAMES
from motionrelay.utils.paths import repo_root


def load_robot(mj):
    directory = repo_root() / "assets/robots/g1"
    root = ET.parse(directory / "g1_29dof.urdf").getroot()
    root.find("mujoco/compiler").set("meshdir", str(directory))
    ET.SubElement(root, "link", name="world")
    joint = ET.SubElement(root, "joint", name="base", type="floating")
    ET.SubElement(joint, "parent", link="world")
    ET.SubElement(joint, "child", link="pelvis")
    spec = mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    spec.worldbody.add_geom(
        type=mj.mjtGeom.mjGEOM_PLANE, group=1, size=[0, 0, 0.2], rgba=[0.63, 0.69, 0.76, 1.0]
    )
    spec.worldbody.add_light(pos=[2, -2, 5], dir=[-0.4, 0.4, -1.0], castshadow=True)
    model = spec.compile()
    model.vis.headlight.ambient[:] = 0.55
    model.vis.headlight.diffuse[:] = 0.7
    model.vis.rgba.haze[:] = [0.52, 0.62, 0.76, 1.0]
    addresses = [int(model.joint(name).qposadr[0]) for name in G1_JOINT_NAMES]
    if sorted(addresses) != list(range(7, 36)):
        raise ValueError("Expected a floating root and 29 G1 joints")
    return model, addresses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion", type=Path)
    parser.add_argument("--key", help="NPZ array, e.g. executed_qpos_36")
    parser.add_argument("--output", type=Path, default=Path("outputs/motion.mp4"))
    parser.add_argument("--size", type=int, default=640)
    args = parser.parse_args()
    qpos = read_motion(args.motion, args.key)
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco as mj

    model, joints = load_robot(mj)
    size = args.size
    model.vis.global_.offwidth = model.vis.global_.offheight = size
    data = mj.MjData(model)
    camera = mj.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = 2.75, -25.0, 135.0
    options = mj.MjvOption()
    options.geomgroup[0] = 0  # URDF collision geometry
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{size}x{size}",
        "-r",
        "50",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    with (
        mj.Renderer(model, height=size, width=size) as renderer,
        subprocess.Popen(command, stdin=subprocess.PIPE) as video,
    ):
        for frame in qpos:
            data.qpos[:7] = frame[:7]
            data.qpos[joints] = frame[7:]
            mj.mj_forward(model, data)
            camera.lookat[:] = [*frame[:2], 0.8]
            renderer.update_scene(data, camera=camera, scene_option=options)
            video.stdin.write(renderer.render().tobytes())
    if video.returncode:
        raise RuntimeError("FFmpeg failed to encode the motion")
    print(f"Saved {len(qpos)} frames to {args.output}")


if __name__ == "__main__":
    main()
