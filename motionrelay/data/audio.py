from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _mono_waveform(waveform: np.ndarray) -> np.ndarray:
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    if waveform.ndim != 1:
        raise ValueError(f"Expected mono or stereo waveform, got shape {waveform.shape}")
    if waveform.size == 0:
        raise ValueError("Raw audio waveform is empty")
    return waveform


def _mono_peak_normalized_waveform(waveform: np.ndarray) -> np.ndarray:
    waveform = _mono_waveform(waveform)
    peak = float(np.max(np.abs(waveform)))
    if peak > 0.0:
        waveform = waveform / peak
    return waveform


def _frame_audio_features_current35(
    waveform: np.ndarray,
    sample_rate: int,
    *,
    fps: int,
    audio_dim: int,
) -> np.ndarray:
    waveform = _mono_peak_normalized_waveform(waveform)
    hop = max(1, int(round(float(sample_rate) / float(fps))))
    window_size = max(hop, int(round(0.05 * float(sample_rate))))
    frame_count = max(1, int(np.ceil(waveform.shape[0] / hop)))
    window = np.hanning(window_size).astype(np.float32)
    prev_mag = None
    rows = []
    for frame_idx in range(frame_count):
        start = frame_idx * hop
        frame = waveform[start : start + window_size]
        if frame.shape[0] < window_size:
            frame = np.pad(frame, (0, window_size - frame.shape[0]))
        frame = frame * window
        rms = np.sqrt(np.mean(frame * frame) + 1e-8)
        zcr = np.mean(np.abs(np.diff(np.signbit(frame).astype(np.float32)))) if frame.shape[0] > 1 else 0.0
        mag = np.abs(np.fft.rfft(frame)).astype(np.float32)
        mag_sum = float(mag.sum() + 1e-8)
        flux = 0.0 if prev_mag is None else float(np.sqrt(np.mean((mag - prev_mag) ** 2)))
        prev_mag = mag

        bands = np.array_split(mag, 32)
        band_energy = np.asarray(
            [float(np.mean(band * band)) if band.size else 0.0 for band in bands], dtype=np.float32
        )
        band_energy = np.log1p(band_energy)
        band_energy = band_energy / max(float(np.max(band_energy)), 1e-6)
        centroid = float((np.arange(mag.shape[0], dtype=np.float32) * mag).sum() / mag_sum)
        centroid = centroid / max(float(mag.shape[0] - 1), 1.0)
        rows.append(np.concatenate([band_energy, np.asarray([rms, zcr, flux + centroid], dtype=np.float32)]))
    features = np.stack(rows, axis=0).astype(np.float32)
    if features.shape[-1] != int(audio_dim):
        raise RuntimeError(f"current35 audio feature expected dim {audio_dim}, got {features.shape[-1]}")
    return features


def frame_audio_features(
    waveform: np.ndarray,
    sample_rate: int,
    *,
    fps: int,
    audio_dim: int,
    feature_type: str,
) -> np.ndarray:
    if int(audio_dim) != 35:
        raise ValueError(f"Raw audio encoders currently produce 35-D features, got audio_dim={audio_dim}")
    if feature_type == "current35":
        return _frame_audio_features_current35(
            waveform, int(sample_rate), fps=int(fps), audio_dim=int(audio_dim)
        )
    raise ValueError(f"Unsupported audio feature type: {feature_type!r}")


def _read_wav_float32(path: str | Path) -> tuple[int, np.ndarray]:
    from scipy.io import wavfile

    audio_path = Path(path).expanduser()
    sample_rate, waveform = wavfile.read(audio_path)
    if np.issubdtype(waveform.dtype, np.integer):
        info = np.iinfo(waveform.dtype)
        waveform = waveform.astype(np.float32) / max(float(max(abs(info.min), info.max)), 1.0)
    else:
        waveform = waveform.astype(np.float32)
    return int(sample_rate), waveform


DEFAULT_CLIP_ROOT = Path("data/finedance")


def _motion_frame_count(path: Path) -> int:
    with np.load(path, allow_pickle=False, mmap_mode="r") as data:
        for key in ("qpos", "qpos_36", "root_pos"):
            if key in data:
                return int(data[key].shape[0])
    raise KeyError(f"{path} has no qpos, qpos_36, or root_pos array")


def _wav_stem_candidates(motion_stem: str) -> list[str]:
    stems = [motion_stem]
    for suffix in ("_smplx", "_retarget"):
        if motion_stem.endswith(suffix):
            stems.append(motion_stem[: -len(suffix)])
    return list(dict.fromkeys(stems))


def _find_wav(wav_root: Path, motion_stem: str) -> Path | None:
    for stem in _wav_stem_candidates(motion_stem):
        path = wav_root / f"{stem}.wav"
        if path.exists():
            return path
    return None


def _pad_or_trim(features: np.ndarray, frames: int) -> np.ndarray:
    features = np.asarray(features, dtype=np.float32)
    if features.shape[0] == frames:
        return features
    if features.shape[0] > frames:
        return features[:frames].astype(np.float32, copy=False)
    pad = np.zeros((frames - features.shape[0], features.shape[1]), dtype=np.float32)
    return np.concatenate([features, pad], axis=0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare 35D frame audio features for FineDance MotionRelay training."
    )
    parser.add_argument("--motion-root", type=Path, default=DEFAULT_CLIP_ROOT / "record_traj" / "g1")
    parser.add_argument("--wav-root", type=Path, default=DEFAULT_CLIP_ROOT / "music_wav")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_CLIP_ROOT / "music_npy")
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--audio-dim", type=int, default=35)
    parser.add_argument("--feature-type", default="current35")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--skip-bad-audio",
        action="store_true",
        help="Skip wav files that cannot be read or encoded instead of stopping the whole job.",
    )
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    motion_root = args.motion_root.expanduser().resolve()
    wav_root = args.wav_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    motion_files = sorted(motion_root.rglob("*.npz"))
    if args.limit is not None:
        motion_files = motion_files[: int(args.limit)]
    if not motion_files:
        raise FileNotFoundError(f"No motion .npz files found under {motion_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    converted = 0
    skipped = 0
    missing = []
    bad_audio = []
    for idx, motion_path in enumerate(motion_files, start=1):
        rel = motion_path.relative_to(motion_root)
        output_path = (output_root / rel).with_suffix(".npy")
        if output_path.exists() and not args.overwrite:
            skipped += 1
            continue
        wav_path = _find_wav(wav_root, motion_path.stem)
        if wav_path is None:
            missing.append(motion_path.name)
            continue
        frames = _motion_frame_count(motion_path)
        try:
            sample_rate, waveform = _read_wav_float32(wav_path)
            features = frame_audio_features(
                waveform,
                sample_rate,
                fps=int(args.fps),
                audio_dim=int(args.audio_dim),
                feature_type=str(args.feature_type),
            )
        except Exception as exc:
            if not args.skip_bad_audio:
                raise
            bad_audio.append((motion_path.name, wav_path.name, type(exc).__name__, str(exc)))
            print(f"[{idx}/{len(motion_files)}] skipped bad audio {wav_path}: {type(exc).__name__}: {exc}")
            continue
        features = _pad_or_trim(features, frames)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, features.astype(np.float32, copy=False))
        converted += 1
        print(f"[{idx}/{len(motion_files)}] wrote {output_path}")

    if missing:
        preview = ", ".join(missing[:10])
        suffix = "" if len(missing) <= 10 else f", ... ({len(missing)} total)"
        raise FileNotFoundError(f"Missing wav files for motion stems: {preview}{suffix}")
    if bad_audio:
        report_path = output_root / "bad_audio_files.txt"
        with report_path.open("w", encoding="utf-8") as f:
            for motion_name, wav_name, error_type, message in bad_audio:
                f.write(f"{motion_name}\t{wav_name}\t{error_type}\t{message}\n")
        print(f"[WARN] skipped {len(bad_audio)} bad audio files; report={report_path}")
    print(
        f"done: converted={converted} skipped={skipped} bad_audio={len(bad_audio)} output_root={output_root}"
    )


if __name__ == "__main__":
    main()
