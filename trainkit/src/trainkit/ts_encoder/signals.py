"""Load numeric time-series files as unnormalized ``[T, C]`` FP32 tensors."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import torch

DEFAULT_MAX_TIME_POINTS = 240000
_SUPPORTED_SUFFIXES = {".npy", ".csv", ".wav", ".flac"}


@dataclass
class TimeSeriesSignal:
    values: torch.Tensor  # [T, C]
    path: Path
    raw_length: int
    sampling_rate: float

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        if self.values.ndim != 2:
            raise ValueError(f"Signal must have shape [T,C], got {tuple(self.values.shape)}")
        if self.values.shape[0] <= 0 or self.values.shape[1] <= 0:
            raise ValueError("Signal time and channel dimensions must be non-empty")
        if self.raw_length < self.length:
            raise ValueError("raw_length cannot be smaller than the loaded signal length")
        if self.sampling_rate <= 0:
            raise ValueError("Effective sampling_rate must be positive")

    @property
    def length(self) -> int:
        return int(self.values.shape[0])

    @property
    def channels(self) -> int:
        return int(self.values.shape[1])

    @property
    def truncated(self) -> bool:
        return self.raw_length > self.length

    def to(self, device: torch.device | str, dtype: torch.dtype | None = None) -> TimeSeriesSignal:
        return replace(self, values=self.values.to(device=device, dtype=dtype or self.values.dtype))


def validate_sampling_rate(value: Any) -> float | None:
    """Validate an optional raw sampling rate; zero selects the documented fallback."""

    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("time_series.sampling_rate must be a finite non-negative number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError("time_series.sampling_rate must be a finite non-negative number")
    return result


def _as_time_channel(values: Any, path: Path) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError(f"Signal must have shape [T,C] or [T], got {array.shape} in {path}")
    if array.shape[0] <= 0 or array.shape[1] <= 0:
        raise ValueError(f"Signal time and channel dimensions must be non-empty: {path}")
    if array.dtype.kind not in "biuf":
        raise TypeError(f"Signal must contain real numeric values, got {array.dtype} in {path}")
    return array


def _read_csv(path: Path) -> np.ndarray:
    # The legacy data is headerless numeric CSV. NumPy also keeps CPU tests
    # independent of pandas, while producing the same [T,C] interpretation.
    return np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)


def _pcm_to_float(array: np.ndarray) -> np.ndarray:
    """Match soundfile's PCM scaling when scipy is the WAV fallback."""

    if array.dtype == np.uint8:
        return (array.astype(np.float32) - 128.0) / 128.0
    if array.dtype.kind == "i":
        scale = float(max(abs(np.iinfo(array.dtype).min), np.iinfo(array.dtype).max))
        return array.astype(np.float32) / scale
    if array.dtype.kind in "ui":
        info = np.iinfo(array.dtype)
        midpoint = (info.max + 1) / 2
        return (array.astype(np.float32) - midpoint) / midpoint
    return array


def _read_audio_with_ffmpeg(path: Path) -> tuple[np.ndarray, int]:
    """Fallback for minimal environments; soundfile remains the normal backend."""

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=sample_rate,channels", "-of", "json", str(path),
        ],
        check=True,
        capture_output=True,
    )
    streams = json.loads(probe.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"Expected exactly one audio stream in {path}")
    sample_rate = int(streams[0]["sample_rate"])
    channels = int(streams[0]["channels"])
    decoded = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
            "-f", "f32le", "-acodec", "pcm_f32le", "-",
        ],
        check=True,
        capture_output=True,
    )
    values = np.frombuffer(decoded.stdout, dtype="<f4")
    if channels <= 0 or values.size % channels:
        raise ValueError(f"Invalid decoded audio shape for {path}")
    return values.reshape(-1, channels), sample_rate


def _read_audio(path: Path) -> tuple[np.ndarray, int]:
    try:
        import soundfile as sf
    except ImportError:
        if path.suffix.lower() == ".wav":
            try:
                from scipy.io import wavfile
            except ImportError:
                wavfile = None
            if wavfile is not None:
                sample_rate, values = wavfile.read(path)
                return _pcm_to_float(np.asarray(values)), int(sample_rate)
        try:
            return _read_audio_with_ffmpeg(path)
        except FileNotFoundError as error:
            raise ImportError(
                f"Reading {path.suffix} requires soundfile (or ffmpeg/ffprobe as a fallback)"
            ) from error
    values, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    return np.asarray(values), int(sample_rate)


def load_signal(
    path: str | Path,
    *,
    sampling_rate: float | None = None,
    max_time_points: int = DEFAULT_MAX_TIME_POINTS,
) -> TimeSeriesSignal:
    """Load one signal, keep its prefix up to the limit, and never normalize it.

    WAV/FLAC use the file's native rate. For NPY/CSV, a missing or zero rate
    becomes ``T_used / 4`` after truncation.
    """

    if isinstance(max_time_points, bool) or not isinstance(max_time_points, int) or max_time_points <= 0:
        raise ValueError("max_time_points must be a positive integer")
    raw_sampling_rate = validate_sampling_rate(sampling_rate)
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix not in _SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported time-series suffix {source.suffix!r}; expected {sorted(_SUPPORTED_SUFFIXES)}")

    native_rate: int | None = None
    if suffix == ".npy":
        values = np.load(source, allow_pickle=False)
    elif suffix == ".csv":
        values = _read_csv(source)
    else:
        values, native_rate = _read_audio(source)

    values = _as_time_channel(values, source)
    raw_length = int(values.shape[0])
    used = values[:max_time_points]
    tensor = torch.from_numpy(np.array(used, dtype=np.float32, order="C", copy=True))
    if native_rate is not None:
        if native_rate <= 0:
            raise ValueError(f"Audio sampling rate must be positive: {source}")
        effective_rate = float(native_rate)
    elif raw_sampling_rate:
        effective_rate = float(raw_sampling_rate)
    else:
        effective_rate = float(tensor.shape[0]) / 4.0
    return TimeSeriesSignal(
        values=tensor,
        path=source,
        raw_length=raw_length,
        sampling_rate=effective_rate,
    )
