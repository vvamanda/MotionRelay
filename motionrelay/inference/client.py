from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from motionrelay.inference.motion_buffer import ReferenceMotionBuffer
from motionrelay.inference.protocol import MotionPlanChunk, RobotStateRequest
from motionrelay.inference.transport import ZmqPlanClient


class ExpiredPlanError(RuntimeError):
    """The tracker has passed the response's committed prefix."""


@dataclass(frozen=True)
class RelayClientConfig:
    connect: str
    tracker_fps: float = 50.0
    request_timeout_ms: int = 30000


class RelayClient:
    def __init__(self, config: RelayClientConfig) -> None:
        self.config = config
        self.buffer = ReferenceMotionBuffer(target_fps=config.tracker_fps)
        self.transport = ZmqPlanClient(config.connect)
        self.last_plan_id: int | None = None

    def request_plan(
        self,
        *,
        tracker_frame: int,
        qpos_36_history: np.ndarray,
        history_fps: float,
        prompt: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MotionPlanChunk:
        request = self._build_request(
            qpos_36_history=qpos_36_history,
            history_fps=history_fps,
            tracker_frame=int(tracker_frame),
            prompt=prompt,
            metadata=dict(metadata or {}),
        )
        return self.transport.request_plan(request, timeout_ms=self.config.request_timeout_ms)

    def begin_request(
        self,
        *,
        tracker_frame: int,
        qpos_36_history: np.ndarray,
        history_fps: float,
        prompt: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RobotStateRequest:
        request = self._build_request(
            qpos_36_history=qpos_36_history,
            history_fps=history_fps,
            tracker_frame=int(tracker_frame),
            prompt=prompt,
            metadata=dict(metadata or {}),
        )
        self.transport.begin_request(request)
        return request

    def _build_request(
        self,
        *,
        tracker_frame: int,
        qpos_36_history: np.ndarray,
        history_fps: float,
        prompt: str | None,
        metadata: dict[str, Any],
    ) -> RobotStateRequest:
        remaining = self.buffer.remaining(int(tracker_frame))
        ear_prefix = None
        if remaining > 0:
            ear_prefix = self.buffer.slice(int(tracker_frame), remaining)
        return RobotStateRequest(
            qpos_36_history=qpos_36_history,
            history_fps=history_fps,
            tracker_frame=int(tracker_frame),
            ear_prefix_qpos_36=ear_prefix,
            ear_prefix_fps=self.config.tracker_fps if ear_prefix is not None else None,
            buffer_remaining_frames=remaining,
            last_plan_id=self.last_plan_id,
            prompt=prompt,
            metadata=metadata,
        )

    def poll_response(self, *, timeout_ms: int = 0) -> MotionPlanChunk | None:
        return self.transport.poll_plan(timeout_ms=timeout_ms)

    def append_response(self, response: MotionPlanChunk, *, current_tracker_frame: int) -> None:
        current = int(current_tracker_frame)
        if current < response.request_tracker_frame:
            raise ValueError(
                "current_tracker_frame cannot precede the frame that launched the replan: "
                f"{current} < {response.request_tracker_frame}"
            )
        elapsed = current - response.request_tracker_frame
        ear_metadata = response.metadata.get("ear", {})
        if bool(ear_metadata.get("applied", False)):
            capacity = int(ear_metadata.get("conditioned_tracker_frames", 0))
            if elapsed > capacity:
                raise ExpiredPlanError(
                    "EAR response arrived after its trained prefix was exhausted: "
                    f"elapsed={elapsed} tracker frames, conditioned={capacity}. "
                    "Reduce planner latency to fit within the trained prefix."
                )
            if not np.array_equal(
                response.qpos_36[:capacity], self.buffer.slice(response.request_tracker_frame, capacity)
            ):
                raise RuntimeError("Planner changed a committed reference frame")
        self.buffer.clip_future(current)
        self.buffer.append_plan(
            plan_id=response.plan_id,
            qpos_36=response.qpos_36,
            source_fps=response.fps,
            skip_frames=elapsed,
            request_tracker_frame=response.request_tracker_frame,
            metadata=response.metadata,
        )
        self.last_plan_id = response.plan_id

    def close(self) -> None:
        self.transport.close()

    def __enter__(self) -> "RelayClient":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
