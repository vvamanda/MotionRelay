"""Generate a G1 reference offline or serve an asynchronous EAR client."""

import argparse
import os
import time
from pathlib import Path

import numpy as np

from motionrelay.data.audio import _read_wav_float32, frame_audio_features
from motionrelay.inference.offline import aligned_ear, initial_batch
from motionrelay.inference.plan import MotionPlan
from motionrelay.inference.protocol import MotionPlanChunk
from motionrelay.inference.torch_planner import TorchRealtimePlanner
from motionrelay.inference.transport import ZmqPlanServer


def read_music(path):
    if path.suffix.lower() == ".wav":
        sr, samples = _read_wav_float32(path)
        values = frame_audio_features(samples, sr, fps=50, audio_dim=35, feature_type="current35")
    else:
        values = np.load(path, allow_pickle=False)
    if values.ndim != 2 or values.shape[1] != 35 or not np.isfinite(values).all():
        raise ValueError("Expected finite [frames, 35] music features at 50 Hz")
    return values.astype(np.float32, copy=False)


def serve(planner, args, audio):
    with ZmqPlanServer(args.bind) as server:
        print(f"EAR planner ready on {args.bind}", flush=True)
        while True:
            request = server.recv_request()
            start = request.tracker_frame
            frames = min(250, args.frames - start)
            if request.history_fps != 50 or frames <= 0:
                raise ValueError("Expected a 50 Hz request inside the target interval")
            plan_start = time.perf_counter()
            previous = None
            prefix = request.ear_prefix_qpos_36
            if prefix is not None:
                if request.ear_prefix_fps != 50:
                    raise ValueError("Expected a 50 Hz committed prefix")
                # A retry after a late response may have fewer than 30 frames left.
                prefix = prefix[:30]
                previous = MotionPlan(prefix, np.zeros((len(prefix), planner.feat_dim), np.float32), 50.0)
            music = None if audio is None else (audio[start : start + frames], np.ones(frames, bool))
            plan = planner.plan(
                seed_qpos_36=request.qpos_36_history,
                text=args.text,
                fps=50.0,
                num_frames=frames,
                audio_features=music,
                previous_plan=previous,
                cfg_text_scale=args.cfg_text,
                cfg_audio_scale=args.cfg_audio,
                cfg_human_scale=0.0,
            )
            plan_end = time.perf_counter()
            plan.metadata.update(
                preserve_same_fps_qpos=True,
                realtime_transport={
                    **request.metadata["realtime_transport"],
                    "plan_start": plan_start,
                    "plan_end": plan_end,
                },
                ear=dict(applied=previous is not None, conditioned_tracker_frames=len(prefix) if previous else 0),
            )
            server.send_plan(
                MotionPlanChunk(
                    plan.qpos_36,
                    50.0,
                    request.request_id,
                    planner.counter,
                    start,
                    metadata=plan.metadata,
                    planning_latency_seconds=plan_end - plan_start,
                )
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--music", type=Path, help="50 Hz [T,35] NPY or WAV")
    parser.add_argument("--seed-motion", type=Path, help="G1 NPZ, first pose only")
    parser.add_argument("--model", choices=("teacher", "student"), default="student")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model-config", type=Path, help="Saved Hydra run YAML")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--frames", type=int)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cfg-text", type=float)
    parser.add_argument("--cfg-audio", type=float, default=1.0)
    parser.add_argument("--override", action="append", default=[], help="Hydra override")
    parser.add_argument("--bind", help="Serve streaming requests at this local ZeroMQ endpoint")
    parser.add_argument("--output", type=Path, default=Path("outputs/reference.npz"))
    args = parser.parse_args()
    audio = read_music(args.music) if args.music else None
    if args.frames is None:
        args.frames = len(audio) if audio is not None else 250
    if args.frames < 1 or (audio is not None and args.frames > len(audio)):
        parser.error("Provide a positive frame count within the available music duration")
    if not args.bind and args.seed_motion is None:
        parser.error("Offline inference requires --seed-motion")
    root = Path(os.getenv("OUTPUT_ROOT", "outputs"))
    teacher = args.model == "teacher"
    checkpoint = args.checkpoint or Path(
        os.getenv(args.model.upper() + "_CKPT", root / args.model / "checkpoints/last.ckpt")
    )
    if args.cfg_text is None:
        args.cfg_text = 2.5 if teacher else 1.0
    planner = TorchRealtimePlanner(
        checkpoint,
        model_config=args.model_config,
        overrides=args.override,
        device=args.device,
        seed=args.seed,
        steps=50 if teacher else 4,
    )
    if args.bind:
        return serve(planner, args, audio)
    from motionrelay.inference.io import first_pose

    initial = initial_batch(
        planner.model,
        first_pose(args.seed_motion),
        args.frames,
        args.text or "",
        None if audio is None else audio[: args.frames],
    )
    result, starts, releases = aligned_ear(
        planner.model, initial, args.frames, seed=args.seed, cfg_text=args.cfg_text, cfg_audio=args.cfg_audio
    )
    qpos = result[0].cpu().numpy()
    if not np.isfinite(qpos).all():
        raise ValueError("Non-finite generated reference")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, qpos_36=qpos, fps=50.0, request_frames=starts, release_frames=releases)
    print(f"Saved {len(qpos)} frames to {args.output}")


if __name__ == "__main__":
    main()
