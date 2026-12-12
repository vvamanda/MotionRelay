import numpy as np
import torch
import torch.nn.functional as F

from motionrelay.robots.g1.kinematics import G1Kinematics
from motionrelay.utils.rotation_conversions import standardize_quaternion


def _normalize_quat_wxyz(quat: np.ndarray) -> np.ndarray:
    quat_t = torch.from_numpy(np.asarray(quat, dtype=np.float32))
    quat_t = standardize_quaternion(F.normalize(quat_t, dim=-1))
    return quat_t.cpu().numpy().astype(np.float32, copy=False)


def _forward_kinematics(
    qpos_36: np.ndarray,
    kinematics: G1Kinematics,
    *,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    body_pos_chunks: list[np.ndarray] = []
    body_quat_chunks: list[np.ndarray] = []
    qpos_t = torch.from_numpy(qpos_36)
    with torch.no_grad():
        for start in range(0, qpos_t.shape[0], batch_size):
            fk = kinematics.forward_kinematics(qpos_t[start : start + batch_size])
            body_pos_chunks.append(fk["body_pos_w"].cpu().numpy().astype(np.float32, copy=False))
            body_quat_chunks.append(fk["body_quat_w"].cpu().numpy().astype(np.float32, copy=False))
    return np.concatenate(body_pos_chunks, axis=0), np.concatenate(body_quat_chunks, axis=0)
