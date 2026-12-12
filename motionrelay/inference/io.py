import numpy as np


def read_motion(path, key=None):
    with np.load(path, allow_pickle=False) as data:
        if key is None:
            key = "qpos_36" if "qpos_36" in data else "qpos"
        qpos = np.asarray(data[key], dtype=np.float32)
        if "fps" in data and not np.isclose(float(data["fps"]), 50.0):
            raise ValueError("Expected 50 Hz motion")
    if qpos.ndim != 2 or qpos.shape[1] != 36 or not len(qpos) or not np.isfinite(qpos).all():
        raise ValueError("Expected finite [frames, 36] G1 qpos")
    return qpos


def first_pose(path):
    return read_motion(path)[0]
