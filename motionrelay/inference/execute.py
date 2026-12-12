"""Run continuous G1 tracking in MimicLite while a separate EAR planner replans."""

import argparse
import time
from pathlib import Path

import numpy as np

from motionrelay.inference.client import ExpiredPlanError, RelayClient, RelayClientConfig
from motionrelay.inference.io import first_pose

FPS = 50
HISTORY = 250
REPLAN_REMAINING = 50
LOOKAHEAD = 64


def commit(client, response, cursor):
    """Align a returned plan to completed simulation steps, never to estimated wall time."""
    start = response.request_tracker_frame
    timing = response.metadata["realtime_transport"]
    prefix = response.metadata["ear"]["conditioned_tracker_frames"]
    try:
        client.append_response(response, current_tracker_frame=cursor)
        activation = cursor
    except ExpiredPlanError as exc:
        # The old buffer is intact. The benchmark retries at the current cursor.
        print(f"[EAR] rejected plan {response.plan_id}: {exc}", flush=True)
        activation = -1
    latency = timing["client_request_total_ms"]
    print(
        f"[EAR] request={start} response={cursor} activate={activation} "
        f"elapsed={cursor - start} latency={latency:.1f}ms remaining={client.buffer.remaining(cursor)}",
        flush=True,
    )
    return dict(
        request_frames=start,
        response_frames=cursor,
        activation_frames=activation,
        prefix_frames=prefix,
        blend_frames=response.metadata["prefix_transition_blend_frames"] if prefix else 0,
        response_ms=latency,
        plan_start=timing["plan_start"],
        plan_end=timing["plan_end"],
    )


def track(client, tracker, frames, events):
    env = tracker.base_env
    if not np.isclose(env.step_dt, 1 / FPS) or not np.isclose(env.physics_dt * env.decimation, 1 / FPS):
        raise ValueError("MimicLite must advance the simulation by 20 ms per policy step")

    buffer = client.buffer
    reference = np.empty((frames, 36), dtype=np.float32)
    executed = np.empty_like(reference)
    sim_steps = np.empty(frames, dtype=np.int64)
    step_start = np.empty(frames)
    step_end = np.empty(frames)
    pending = None
    misses = 0
    init_started = time.perf_counter()
    tracker.initialize(buffer.qpos_36, fps=FPS, lookahead=LOOKAHEAD)
    print(f"[EAR] initial reset and observation took {time.perf_counter() - init_started:.3f}s", flush=True)
    started = time.perf_counter()
    for cursor in range(frames):
        if pending is not None:
            response = client.poll_response(timeout_ms=0)
            if response is not None:
                if response.request_tracker_frame != pending:
                    raise RuntimeError("Unexpected EAR request frame")
                events.append(commit(client, response, cursor))
                pending = None

        remaining = buffer.remaining(cursor)
        if remaining == 0:
            raise RuntimeError(f"Reference buffer underrun at simulation frame {cursor}, request={pending}")
        if pending is None and remaining <= REPLAN_REMAINING and buffer.frames < frames:
            # Paper protocol: history is the reference already sent to the policy.
            indices = np.clip(np.arange(cursor - HISTORY, cursor), 0, cursor - 1)
            client.begin_request(
                tracker_frame=cursor, qpos_36_history=reference[indices], history_fps=FPS
            )
            pending = cursor

        reference[cursor] = buffer.qpos_36[cursor]
        step_start[cursor] = time.perf_counter()
        executed[cursor] = tracker.step(buffer.qpos_36, cursor, fps=FPS, lookahead=LOOKAHEAD)
        # Read back the simulator's own step count to catch implicit episode resets.
        sim_steps[cursor] = env.episode_length_buf[0].item()
        if sim_steps[cursor] != cursor + 1 or tracker.reset_count != 1:
            raise RuntimeError(f"MimicLite episode interrupted at frame {cursor}")
        step_end[cursor] = time.perf_counter()

        # Pace completed physics steps against absolute deadlines, as in the benchmark.
        slack = started + (cursor + 1) / FPS - step_end[cursor]
        if slack > 0:
            time.sleep(slack)
        else:
            misses += 1

    duration = time.perf_counter() - started
    if not np.isfinite(executed).all():
        raise RuntimeError("Non-finite G1 state from MimicLite")
    # Both processes share the host monotonic clock. Count actual simulator steps
    # completed during each planner call, excluding transport and polling time.
    trace = {key: np.asarray([event[key] for event in events]) for key in events[0]}
    for key in ("plan_start", "plan_end"):
        trace[key] -= started
    step_end -= started
    overlap = np.searchsorted(step_end, trace["plan_end"]) - np.searchsorted(step_end, trace["plan_start"])
    print(
        f"[EAR] {frames} simulation steps in {duration:.3f}s ({frames / duration:.2f} Hz), "
        f"late ticks={misses}, resets={tracker.reset_count}, steps during planning={overlap.tolist()}",
        flush=True,
    )
    return dict(
        qpos_36=reference,
        executed_qpos_36=executed,
        fps=FPS,
        sim_steps=sim_steps,
        reset_count=tracker.reset_count,
        execution_seconds=duration,
        deadline_misses=misses,
        step_start=step_start - started,
        step_end=step_end,
        overlap_steps=overlap,
        **trace,
    )


def run(args, client):
    from motionrelay.tracking.mimic_lite_bridge import MimicLiteTrackingBridge

    # Only the initial request blocks. Both startup costs precede the control clock.
    seed = np.repeat(first_pose(args.seed_motion)[None], HISTORY, axis=0)
    first = client.request_plan(tracker_frame=0, qpos_36_history=seed, history_fps=FPS)
    events = [commit(client, first, 0)]
    tracker = MimicLiteTrackingBridge(
        checkpoint_path=args.policy,
        tracking_root=args.tracking_root,
        dataset_root=args.tracking_data,
        device=args.tracking_device,
        seed=args.seed,
        initial_root_height_offset=0.04,
    )
    try:
        tracker.zero_initial_velocity = True
        values = track(client, tracker, args.frames, events)
    finally:
        tracker.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **values)
    print(f"Saved {args.frames} reference and executed frames to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connect", required=True)
    parser.add_argument("--seed-motion", type=Path, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tracking-root", type=Path, required=True)
    parser.add_argument("--tracking-data", type=Path, required=True)
    parser.add_argument("--tracking-device", default="cuda:0")
    parser.add_argument("--policy", type=Path, required=True)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    with RelayClient(RelayClientConfig(args.connect, request_timeout_ms=120000)) as client:
        run(args, client)


if __name__ == "__main__":
    main()
