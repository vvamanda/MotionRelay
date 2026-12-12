from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from motionrelay.tracking.ppo_bridge import (
    _insert_path,
    _unwrap_base_env,
)


def _zero_ranges(mapping: Any) -> None:
    if mapping is None:
        return
    for key in list(mapping.keys()):
        mapping[key] = [0.0, 0.0]


def _checkpoint_cfg(checkpoint_path: Path) -> Any:
    from omegaconf import OmegaConf

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "cfg" not in state:
        raise KeyError(f"MimicLite checkpoint does not contain its training cfg: {checkpoint_path}")
    cfg = OmegaConf.create(OmegaConf.to_container(state["cfg"], resolve=False))
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)
    return cfg


def _first_motion_filename(dataset_root: Path, command_cfg: Any) -> str:
    for motion_cfg in command_cfg.motion_cfgs.values():
        filenames = motion_cfg.get("filenames")
        if filenames:
            return str(filenames[0])
        filenames_path = motion_cfg.get("filenames_path")
        if filenames_path:
            split_path = Path(str(filenames_path)).expanduser()
            if not split_path.is_absolute():
                split_path = dataset_root / split_path
            if split_path.is_file():
                for line in split_path.read_text(encoding="utf-8").splitlines():
                    filename = line.strip()
                    if filename:
                        return filename

    manifest_path = dataset_root / "manifest.json"
    motions_subdir = "motions"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        motions_subdir = str(manifest.get("motions_subdir", motions_subdir))
    candidates = sorted((dataset_root / motions_subdir).glob("*.npz"))
    if not candidates:
        raise FileNotFoundError(f"No bootstrap motion found under {dataset_root}")
    return candidates[0].name


def _dataset_root_from_cfg(command_cfg: Any) -> Path:
    for motion_cfg in command_cfg.motion_cfgs.values():
        raw = motion_cfg.path
        if isinstance(raw, (list, tuple)):
            raw = raw[0]
        path = Path(str(raw)).expanduser().resolve()
        if (path / "manifest.json").is_file():
            return path
    raise FileNotFoundError(
        "Could not infer an any4hdmi dataset root from checkpoint task.command.motion_cfgs"
    )


def _prepare_cfg(
    *,
    checkpoint_path: Path,
    dataset_root: str | Path | None,
    seed: int,
    headless: bool,
    device: str,
) -> tuple[Any, Path]:
    from omegaconf import OmegaConf

    cfg = _checkpoint_cfg(checkpoint_path)
    command_cfg = cfg.task.command
    root = (
        Path(dataset_root).expanduser().resolve()
        if dataset_root is not None
        else _dataset_root_from_cfg(command_cfg)
    )
    if not (root / "manifest.json").is_file():
        raise FileNotFoundError(f"MimicLite any4hdmi manifest not found: {root / 'manifest.json'}")

    # Environment construction needs a dataset. Loading one real training clip is
    # sufficient because the bridge replaces it with the live MotionRelay reference before
    # reset; this avoids materializing the complete training set in every worker.
    bootstrap_filename = _first_motion_filename(root, command_cfg)
    command_cfg.motion_cfgs = {
        "motionrelay_bridge_bootstrap": {
            "path": str(root),
            "weight": 1.0,
            "full_motion": True,
            "shard": False,
            "filenames": [bootstrap_filename],
        }
    }
    command_cfg.rewind_prob = 0.0
    command_cfg.replay_motion = False
    command_cfg.start_from_zero = False
    command_cfg.init_joint_pos_noise = 0.0
    command_cfg.init_joint_vel_noise = 0.0
    _zero_ranges(command_cfg.get("pose_range"))
    _zero_ranges(command_cfg.get("velocity_range"))

    cfg.task.num_envs = 1
    cfg.task.max_episode_length = 10_000_000
    cfg.task.termination = OmegaConf.create({})
    cfg.task.randomization = OmegaConf.create({})
    cfg.seed = int(seed)
    cfg.headless = bool(headless)
    cfg.backend = "mjlab"
    cfg.device = str(device)
    cfg.checkpoint_path = str(checkpoint_path)
    cfg.setdefault("app", {})
    cfg.app.headless = bool(headless)
    cfg.app.enable_cameras = False
    return cfg, root


class _LiveMotionDataset:
    """Single-motion any4hdmi-compatible dataset backed by the active MotionRelay tail."""

    def __init__(
        self,
        *,
        body_names: list[str],
        joint_names: list[str],
        device: torch.device,
    ):
        self.body_names = list(body_names)
        self.joint_names = list(joint_names)
        self.motion_paths = [Path("motionrelay_live_reference.npz")]
        self.device = torch.device(device)
        self.data = None
        self.starts = torch.zeros(1, dtype=torch.long, device=self.device)
        self.ends = torch.ones(1, dtype=torch.long, device=self.device)
        self.lengths = torch.ones(1, dtype=torch.long, device=self.device)
        self.start_t = 0

    @property
    def num_motions(self) -> int:
        return 1

    @property
    def num_steps(self) -> int:
        return int(self.ends[0].item())

    def to(self, device: torch.device | str) -> "_LiveMotionDataset":
        target = torch.device(device)
        self.device = target
        self.starts = self.starts.to(target)
        self.ends = self.ends.to(target)
        self.lengths = self.lengths.to(target)
        if self.data is not None:
            self.data = self.data.to(target)
        return self

    def replace(self, data: Any, *, start_t: int) -> None:
        length = len(data)
        if length <= 0:
            raise ValueError("Live motion dataset cannot be empty")
        self.data = data
        self.starts.zero_()
        self.ends.fill_(length)
        self.lengths.fill_(length)
        self.start_t = int(start_t)

    def get_slice(
        self,
        motion_ids: torch.Tensor,
        starts: torch.Tensor,
        steps: torch.Tensor,
    ) -> Any:
        if self.data is None:
            raise RuntimeError("Live motion dataset has not been populated")
        starts = starts.to(device=self.device, dtype=torch.long)
        steps = steps.to(device=self.device, dtype=torch.long)
        idx = starts.unsqueeze(1) + steps.unsqueeze(0)
        idx.clamp_(0, self.num_steps - 1)
        return self.data[idx]

    def sample_motion(
        self,
        env_ids: torch.Tensor,
        *,
        terminated_t: torch.Tensor,
        rewind_mask: torch.Tensor,
        rewind_steps: torch.Tensor,
    ) -> Any:
        del terminated_t, rewind_mask, rewind_steps
        from any4hdmi import MotionSample

        count = int(env_ids.numel())
        return MotionSample(
            motion_id=torch.zeros(count, dtype=torch.long, device=self.device),
            motion_len=torch.full((count,), self.num_steps, dtype=torch.long, device=self.device),
            start_t=torch.full((count,), self.start_t, dtype=torch.long, device=self.device),
        )


class MimicLiteTrackingBridge:
    """Run a trained MimicLite policy against live MotionRelay ``qpos_36`` references."""

    def __init__(
        self,
        *,
        checkpoint_path: str | Path,
        tracking_root: str | Path,
        dataset_root: str | Path | None = None,
        headless: bool = True,
        device: str | torch.device | None = None,
        seed: int = 0,
        initial_root_height_offset: float = 0.04,
    ) -> None:
        self.tracking_root = Path(tracking_root).expanduser().resolve()
        for package_root in (
            self.tracking_root / "active-adaptation",
            self.tracking_root / "mimic-lite",
            self.tracking_root / "any4hdmi" / "src",
        ):
            _insert_path(package_root)
        os.environ.setdefault("MUJOCO_GL", "egl")
        # All G1 assets used by this checkpoint are already cached locally. Avoid
        # a Hugging Face metadata request every time a per-motion worker starts;
        # otherwise an SSH/proxy disconnect can abort an otherwise local rollout.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

        checkpoint = Path(checkpoint_path).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        device_text = str(device) if device is not None else "cuda:0"
        if device_text.isdigit():
            device_text = f"cuda:{device_text}"

        random.seed(int(seed))
        np.random.seed(int(seed))
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

        self.cfg, self.dataset_root = _prepare_cfg(
            checkpoint_path=checkpoint,
            dataset_root=dataset_root,
            seed=int(seed),
            headless=bool(headless),
            device=device_text,
        )
        self.initial_root_height_offset = float(initial_root_height_offset)
        self.zero_initial_velocity = False

        import active_adaptation as aa

        aa.init(self.cfg, auto_rank=False)
        # aa.init normalizes mjlab to bare "cuda"; use the explicitly selected
        # visible device for policy construction and simulator tensors.
        self.cfg.device = device_text
        from active_adaptation.helpers import make_env_policy
        from torchrl.envs.utils import ExplorationType

        self.ExplorationType = ExplorationType
        self.env, self.policy = make_env_policy(
            self.cfg.task,
            self.cfg.algo,
            seed=int(seed),
            headless=bool(headless),
            device=device_text,
            checkpoint_path=str(checkpoint),
        )
        self.env.eval()
        self.base_env = _unwrap_base_env(self.env)
        self.base_env.eval()
        self.cmd = self.base_env.command_manager
        self.asset = self.cmd.asset
        self.rollout_policy = self.policy.get_rollout_policy("eval")
        self.carry = None
        self.reset_count = 0

        from any4hdmi.core.model import body_names_from_model, hinge_joint_info
        from any4hdmi.fk.runner import FKRunner
        from any4hdmi.utils.mjcf import resolve_mjcf_path

        manifest = json.loads((self.dataset_root / "manifest.json").read_text(encoding="utf-8"))
        mjcf_ref = manifest.get("mjcf", manifest.get("mjcf_path"))
        if mjcf_ref is None:
            raise KeyError(f"Dataset manifest has no mjcf reference: {self.dataset_root}")
        mjcf_path = resolve_mjcf_path(mjcf_ref, dataset_root=self.dataset_root)
        self.fk = FKRunner(mjcf_path, batch_size=128, device=self.base_env.device)
        self._fk_body_names = body_names_from_model(self.fk.model)
        self._fk_joint_names, _, _ = hinge_joint_info(self.fk.model)

        original_dataset = self.cmd.dataset
        self.live_dataset = _LiveMotionDataset(
            body_names=list(original_dataset.body_names),
            joint_names=list(original_dataset.joint_names),
            device=self.base_env.device,
        )
        self._body_indices = torch.tensor(
            [self._fk_body_names.index(name) for name in self.live_dataset.body_names],
            dtype=torch.long,
            device=self.fk.device,
        )
        self._joint_indices = torch.tensor(
            [self._fk_joint_names.index(name) for name in self.live_dataset.joint_names],
            dtype=torch.long,
            device=self.fk.device,
        )
        self._asset_to_qpos = torch.tensor(
            [self.asset.joint_names.index(name) for name in self._fk_joint_names],
            dtype=torch.long,
            device=self.base_env.device,
        )
        self.cmd.dataset = self.live_dataset
        self._past_frames = max(0, -int(torch.min(self.cmd.future_steps).item()))
        self._future_frames = int(torch.max(self.cmd.future_steps).item())
        self._plan = None

    @property
    def device(self) -> torch.device:
        return self.base_env.device

    @property
    def max_reference_frames(self) -> int:
        return 2**31 - 1

    def close(self) -> None:
        try:
            self.env.close()
        except TypeError:
            pass

    def _motion_data(self, qpos_36: np.ndarray, *, fps: float) -> Any:
        from any4hdmi import MotionData
        from any4hdmi.utils.dataset import compute_motion_qvel

        qpos = np.asarray(qpos_36, dtype=np.float32).copy()
        if qpos.ndim != 2 or qpos.shape[1] != self.fk.model.nq:
            raise ValueError(f"qpos_36 must have shape (T,{self.fk.model.nq}), got {qpos.shape}")
        quat_norm = np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
        qpos[:, 3:7] /= np.maximum(quat_norm, 1.0e-8)
        qvel = compute_motion_qvel(self.fk.model, qpos, float(fps))
        qpos_t = torch.as_tensor(qpos, dtype=torch.float32, device=self.fk.device)
        qvel_t = torch.as_tensor(qvel, dtype=torch.float32, device=self.fk.device)
        fk = self.fk.forward_kinematics(qpos_t, qvel_t)
        length = qpos_t.shape[0]
        return MotionData(
            motion_id=torch.zeros(length, dtype=torch.long, device=self.fk.device),
            step=torch.arange(length, dtype=torch.long, device=self.fk.device),
            body_pos_w=fk["body_pos_w"].index_select(1, self._body_indices),
            body_lin_vel_w=fk["body_lin_vel_w"].index_select(1, self._body_indices),
            body_quat_w=fk["body_quat_w"].index_select(1, self._body_indices),
            body_ang_vel_w=fk["body_ang_vel_w"].index_select(1, self._body_indices),
            joint_pos=fk["joint_pos"].index_select(1, self._joint_indices),
            joint_vel=fk["joint_vel"].index_select(1, self._joint_indices),
            device=self.fk.device,
            batch_size=[length],
        ).to(self.device)

    def _install_reference(self, plan: np.ndarray, cursor: int, lookahead: int, fps: float) -> None:
        # The buffer replaces its array on commit. Batch FK once for the new tail
        # and its past context, keeping the policy's rolling window unchanged.
        past = self._past_frames
        if cursor < past:
            window = self._initial_windows[cursor]
        else:
            if self._plan is not plan:
                self._data = self._motion_data(plan[cursor - past:], fps=fps)
                self._plan, self._origin = plan, cursor
            offset = cursor - self._origin
            window = self._data[offset:offset + past + lookahead]
        self.live_dataset.replace(window, start_t=past)
        self.cmd.motion_ids.zero_()
        self.cmd.motion_len.fill_(len(window))
        self.cmd.t.fill_(past)

    @torch.inference_mode()
    def initialize(self, plan: np.ndarray, *, fps: float, lookahead: int) -> None:
        # Forward differences need the next pose. At the true end of a plan
        # the batch and the rolling window share the same terminal velocity.
        if self._future_frames + 1 >= lookahead:
            raise ValueError("MimicLite observation horizon exceeds the tracking lookahead")
        if self.carry is not None:
            raise RuntimeError("MimicLite is already tracking")
        # The original tracker pads missing history with the *current* pose.
        # Each startup window therefore has different padding and velocities.
        self._initial_windows = []
        for cursor in range(min(self._past_frames, len(plan))):
            padding = np.repeat(plan[cursor:cursor + 1], self._past_frames - cursor, axis=0)
            window = np.concatenate((padding, plan[:cursor + lookahead]))
            self._initial_windows.append(self._motion_data(window, fps=fps))
        self._install_reference(plan, 0, lookahead, fps)
        self.carry = self.env.reset()
        self.reset_count += 1
        self.cmd.t.fill_(self._past_frames)
        self._apply_initial_state_protocol()
        self._refresh_carry_observation()

    def _refresh_carry_observation(self) -> None:
        self.cmd._read_current_robot_state()
        self.cmd._refresh_future_buffers()
        self.cmd.update()
        self.base_env._compute_observation(self.carry)

    def _apply_initial_state_protocol(self) -> None:
        """Match the existing benchmark's reference-pose reset protocol.

        MimicLite normally initializes velocities from finite differences of the
        reference.  The shared MotionRelay benchmark instead starts at the reference
        pose, applies the existing root-height lift, and zeros velocities once
        at reset.  Reference frames themselves are intentionally left unchanged.
        """

        sim_data = self.asset.data.data
        indexing = self.asset.data.indexing
        if self.initial_root_height_offset:
            root_z_adr = int(indexing.free_joint_q_adr[2])
            sim_data.qpos[0, root_z_adr] += self.initial_root_height_offset
        if self.zero_initial_velocity:
            sim_data.qvel[0].zero_()
        self.base_env.sim.forward()

    def _current_qpos_36(self) -> np.ndarray:
        sim_data = self.asset.data.data
        indexing = self.asset.data.indexing
        free_qpos = sim_data.qpos[0, indexing.free_joint_q_adr].clone()
        free_qpos[:3] -= self.base_env.scene.env_origins[0]
        joint_pos = self.asset.data.joint_pos[0].index_select(0, self._asset_to_qpos)
        qpos = torch.cat((free_qpos, joint_pos), dim=0)
        return qpos.detach().cpu().numpy().astype(np.float32, copy=False)

    @torch.inference_mode()
    def step(self, plan: np.ndarray, cursor: int, *, fps: float, lookahead: int) -> np.ndarray:
        """Advance one policy and physics step without resetting the episode."""
        from torchrl.envs.utils import set_exploration_type

        if cursor:
            self._install_reference(plan, cursor, lookahead, fps)
            self._refresh_carry_observation()
        with set_exploration_type(self.ExplorationType.DETERMINISTIC):
            self.carry = self.rollout_policy(self.carry)
            _, self.carry = self.env.step_and_maybe_reset(self.carry)
        return self._current_qpos_36()
