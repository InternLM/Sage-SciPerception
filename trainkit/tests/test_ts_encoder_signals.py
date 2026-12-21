"""Unit tests for the migrated FP32 time-series signal loader and encoder lengths."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from trainkit.ts_encoder import signals as signals_mod  # noqa: E402
from trainkit.ts_encoder.encoder import encoder_output_length  # noqa: E402
from trainkit.ts_encoder.signals import DEFAULT_MAX_TIME_POINTS, load_signal  # noqa: E402


def _reference_output_length(length: int) -> int:
    subrate = max(torch.tensor(length) / 500, torch.tensor(1.0))
    query_max = torch.tensor([2])
    st = subrate * query_max
    ps = torch.ceil(st)
    total = 0
    start = 0
    while start < length:
        end = min(start + 12800, length)
        chunk_length = end - start
        le = torch.tensor(chunk_length)
        chunk_output_length = torch.ceil((le - ps) / st + 1) * query_max
        encoder_length = (chunk_output_length.long() + 1) // 2
        total += int(encoder_length.item())
        if end >= length:
            break
        start += 12800
    return total


def test_npy_shape_fp32_prefix_truncation_and_fallback_rate(tmp_path: Path) -> None:
    path = tmp_path / "signal.npy"
    np.save(path, np.arange(10, dtype=np.float32))
    signal = load_signal(path, max_time_points=4)
    assert tuple(signal.values.shape) == (4, 1)
    assert signal.values.dtype == torch.float32
    assert signal.raw_length == 10
    assert signal.length == 4
    assert signal.truncated
    assert signal.sampling_rate == 1.0
    assert signal.values.float().squeeze(1).tolist() == [0, 1, 2, 3]


def test_fp32_values_are_not_rounded_through_bf16(tmp_path: Path) -> None:
    path = tmp_path / "signal.npy"
    expected = np.array([1.0 + 2**-20], dtype=np.float32)
    np.save(path, expected)
    signal = load_signal(path)
    assert signal.values.dtype == torch.float32
    assert torch.equal(signal.values[:, 0], torch.from_numpy(expected))
    assert signal.values.item() != torch.tensor(expected[0]).bfloat16().item()


def test_default_limit_is_240000(tmp_path: Path) -> None:
    assert DEFAULT_MAX_TIME_POINTS == 240000
    path = tmp_path / "long.npy"
    np.save(path, np.zeros(240001, dtype=np.float32))
    signal = load_signal(path, sampling_rate=10)
    assert signal.raw_length == 240001
    assert signal.length == 240000
    assert signal.sampling_rate == 10.0


def test_csv_headerless_numeric_and_zero_rate(tmp_path: Path) -> None:
    path = tmp_path / "signal.csv"
    np.savetxt(path, np.arange(12, dtype=np.float32).reshape(6, 2), delimiter=",")
    signal = load_signal(path, sampling_rate=0, max_time_points=4)
    assert tuple(signal.values.shape) == (4, 2)
    assert signal.channels == 2
    assert signal.raw_length == 6
    assert signal.sampling_rate == 1.0
    assert signal.values[0].float().tolist() == [0, 1]
    single = tmp_path / "single.csv"
    single.write_text("1\n2\n3\n", encoding="utf-8")
    assert tuple(load_signal(single).values.shape) == (3, 1)


def test_wav_uses_native_rate_and_preserves_channels(tmp_path: Path) -> None:
    wavfile = pytest.importorskip("scipy.io.wavfile")
    path = tmp_path / "audio.wav"
    pcm = np.zeros((8, 2), dtype=np.int16)
    pcm[:, 0] = np.arange(8, dtype=np.int16) * 100
    pcm[:, 1] = -32768
    wavfile.write(path, 8000, pcm)
    signal = load_signal(path, sampling_rate=123, max_time_points=5)
    assert signal.sampling_rate == 8000.0
    assert tuple(signal.values.shape) == (5, 2)
    assert signal.raw_length == 8
    assert signal.values[0, 1].item() == -1.0
    assert signal.values[1, 0].item() == 100 / 32768


def test_flac_uses_native_rate_and_audio_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wavfile = pytest.importorskip("scipy.io.wavfile")
    wav = tmp_path / "audio.wav"
    flac = tmp_path / "audio.flac"
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        wavfile.write(wav, 16000, (np.arange(32, dtype=np.int16) * 100).reshape(16, 2))
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(wav), str(flac)],
            check=True,
            capture_output=True,
        )
    else:
        flac.write_bytes(b"fLaC")
        pcm = (np.arange(32, dtype=np.float32) / 100.0).reshape(16, 2)

        def _fake_run(cmd: list[str], **kwargs: object) -> SimpleNamespace:
            if cmd[0] == "ffprobe":
                return SimpleNamespace(stdout=b'{"streams":[{"sample_rate":"16000","channels":2}]}')
            return SimpleNamespace(stdout=pcm.astype("<f4").tobytes())

        monkeypatch.setitem(sys.modules, "soundfile", None)
        monkeypatch.setattr(signals_mod.subprocess, "run", _fake_run)
    signal = load_signal(flac, max_time_points=8)
    assert signal.sampling_rate == 16000.0
    assert signal.raw_length == 16
    assert tuple(signal.values.shape) == (8, 2)
    assert signal.values.dtype == torch.float32


def test_does_not_normalize_loaded_values(tmp_path: Path) -> None:
    path = tmp_path / "signal.npy"
    np.save(path, np.array([[1.0], [3.0], [9.0]], dtype=np.float32))
    signal = load_signal(path, sampling_rate=50)
    assert signal.sampling_rate == 50.0
    assert signal.values.float().squeeze(1).tolist() == [1.0, 3.0, 9.0]
    assert signal.values.float().mean().item() != 0.0


def test_invalid_shapes_rates_and_suffixes_fail(tmp_path: Path) -> None:
    path = tmp_path / "bad.npy"
    np.save(path, np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="shape"):
        load_signal(path)
    with pytest.raises(ValueError, match="sampling_rate"):
        load_signal(path, sampling_rate=-1)
    with pytest.raises(ValueError, match="Unsupported"):
        load_signal(tmp_path / "signal.txt")
    np.save(tmp_path / "object.npy", np.array([{"not": "numeric"}], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError):
        load_signal(tmp_path / "object.npy")


def test_encoder_output_length_boundaries() -> None:
    lengths = [
        1, 2, 3, 4, 5, 31, 32, 33, 499, 500, 501, 502, 12798, 12799,
        12800, 12801, 12802, 25599, 25600, 25601, 65537, 239999, 240000,
    ]
    for length in lengths:
        assert encoder_output_length(length) == _reference_output_length(length)
    for invalid in (0, -1, 240001):
        with pytest.raises(ValueError):
            encoder_output_length(invalid)
