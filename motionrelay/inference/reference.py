from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def normalize_quat_wxyz(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm < 1e-8:
        raise ValueError("Quaternion norm is too small")
    q = q / norm
    if q[0] < 0.0:
        q = -q
    return q.astype(np.float32, copy=False)


def resample_qpos(qpos_36: np.ndarray, source_fps: float, target_fps: float) -> np.ndarray:
    qpos_36 = np.asarray(qpos_36, dtype=np.float32)
    if qpos_36.ndim != 2 or qpos_36.shape[1] != 36:
        raise ValueError(f"Expected qpos_36 shape (T,36), got {qpos_36.shape}")
    if np.isclose(float(source_fps), float(target_fps)):
        out = qpos_36.copy()
        out[:, 3:7] = np.stack([normalize_quat_wxyz(q) for q in out[:, 3:7]], axis=0)
        return out.astype(np.float32, copy=False)
    if qpos_36.shape[0] == 1:
        out = qpos_36.copy()
        out[:, 3:7] = normalize_quat_wxyz(out[0, 3:7])
        return out.astype(np.float32, copy=False)
    source_t = np.arange(qpos_36.shape[0], dtype=np.float64) / float(source_fps)
    duration = float(source_t[-1])
    target_frames = int(np.floor(duration * float(target_fps))) + 1
    target_t = np.arange(target_frames, dtype=np.float64) / float(target_fps)
    target_t = np.clip(target_t, source_t[0], source_t[-1])
    out = np.empty((target_frames, 36), dtype=np.float32)
    for dim in list(range(3)) + list(range(7, 36)):
        out[:, dim] = np.interp(target_t, source_t, qpos_36[:, dim]).astype(np.float32)
    quat_wxyz = np.stack([normalize_quat_wxyz(q) for q in qpos_36[:, 3:7]], axis=0)
    slerp = Slerp(source_t, Rotation.from_quat(quat_wxyz[:, [1, 2, 3, 0]]))
    target_xyzw = slerp(target_t).as_quat().astype(np.float32)
    out[:, 3:7] = target_xyzw[:, [3, 0, 1, 2]]
    out[:, 3:7] = np.stack([normalize_quat_wxyz(q) for q in out[:, 3:7]], axis=0)
    return out.astype(np.float32, copy=False)
