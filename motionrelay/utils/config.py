from pathlib import Path
from typing import Any

import torch
from hydra.utils import instantiate


def _config_dir():
    return Path(__file__).resolve().parents[2] / "configs"


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    return torch.device(name)


def _generation_state_dict(payload: Any) -> tuple[dict[str, torch.Tensor], bool]:
    state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    if not isinstance(state_dict, dict):
        raise ValueError("Generation checkpoint does not contain a state dict")
    distilled = any(str(key).startswith("student.") for key in state_dict)
    if distilled:
        state_dict = {
            str(key)[len("student.") :]: value
            for key, value in state_dict.items()
            if str(key).startswith("student.")
        }
    return state_dict, distilled


def _load_model(cfg: Any, ckpt_path: str, device: torch.device):
    model = instantiate(cfg.model)
    payload = torch.load(ckpt_path, map_location="cpu")
    state_dict, distilled = _generation_state_dict(payload)
    model.load_state_dict(state_dict, strict=True)
    if isinstance(payload, dict):
        print(
            f"[INFO] Loaded generation checkpoint path={ckpt_path} "
            f"global_step={payload.get('global_step')} epoch={payload.get('epoch')}"
        )
    if distilled:
        print("[INFO] Auto-selected student.* weights from distilled checkpoint")
    return model.to(device).eval()


def load_saved_model_config(path, current):
    """Read just the model from a paper run and rebind its external resources."""
    from omegaconf import OmegaConf

    saved = OmegaConf.load(path)
    model = OmegaConf.to_container(saved.model, resolve=True)
    if "rtc_training_max_delay" in model:
        model["ear_training_max_delay"] = model.pop("rtc_training_max_delay")

    # Only accept the model classes present in the current recipe. This also
    # handles renamed package paths without importing the old project.
    def migrate(node, template):
        if "_target_" in node:
            target = template["_target_"]
            if node["_target_"].split(".")[-1] != target.split(".")[-1]:
                raise ValueError(f"Unexpected model component {node['_target_']}")
            node["_target_"] = target
        for key, value in node.items():
            if isinstance(value, dict):
                migrate(value, template[key])

    migrate(model, current)
    for component, fields in {
        "representation": ("stats_path", "kinematics_path"),
        "motion_vae": ("checkpoint_path", "latent_stats_path"),
        "text_encoder": ("model_name",),
        "diffusion": ("sampling_steps",),
    }.items():
        for field in fields:
            model[component][field] = current[component][field]
    return model
