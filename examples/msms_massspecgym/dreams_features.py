"""Standalone pure-PyTorch DreaMS SSL backbone + calibrated isomer-ranking readout."""

from __future__ import annotations

import math
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LABELS = ("A", "B", "C", "D", "E", "F", "G", "H")
N_FP_BITS = 4263  # 4096-bit Morgan (radius=2) + 167-bit MACCS
MAX_PEAKS = 64


class FourierFeatures(nn.Module):
    def __init__(self, num_freqs: int) -> None:
        super().__init__()
        self.b = nn.Parameter(torch.zeros(1, num_freqs), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = 2.0 * math.pi * (x @ self.b)
        return torch.cat((torch.cos(proj), torch.sin(proj)), dim=-1)


class _MLP(nn.Module):
    def __init__(self, in_dim: int, hid: int, out_dim: int, depth: int, bias: bool = True) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for idx in range(depth):
            layers.append(nn.Linear(in_dim if idx == 0 else hid, out_dim if idx == depth - 1 else hid, bias=bias))
            if idx != depth - 1:
                layers.append(nn.Dropout(0.1))
            layers.append(nn.ReLU())
        self.ff = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff(x)


class _MHA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, use_bias: bool, d_graph: int = 0) -> None:
        super().__init__()
        self.d_model, self.n_heads, self.head_dim = d_model, n_heads, d_model // n_heads
        self.scale = self.head_dim ** -0.5
        self.weights = nn.Parameter(torch.empty(4 * d_model, d_model))
        self.biases = nn.Parameter(torch.zeros(4 * d_model)) if use_bias else None
        self.lin_graphormer = nn.Linear(d_graph, n_heads, bias=False) if d_graph else None

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, ff: torch.Tensor | None, sum_bias: torch.Tensor | None
    ) -> torch.Tensor:
        bs, seq_len, _ = x.shape
        qkv_b = None if self.biases is None else self.biases[: 3 * self.d_model]
        q, k, v = F.linear(x, self.weights[: 3 * self.d_model], qkv_b).chunk(3, dim=-1)
        q, k, v = (t.reshape(bs, seq_len, self.n_heads, self.head_dim).transpose(1, 2) for t in (q, k, v))
        att = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if self.lin_graphormer is not None and ff is not None:
            p = self.lin_graphormer(ff)
            att = att + (p.unsqueeze(2) - p.unsqueeze(1)).permute(0, 3, 1, 2)
        elif sum_bias is not None:
            att = att + sum_bias
        att = att.masked_fill(mask.unsqueeze(1).unsqueeze(-1), -1e9)
        out = torch.matmul(F.softmax(att.float(), dim=-1).to(v.dtype), v)
        out = out.transpose(1, 2).reshape(bs, seq_len, self.d_model)
        o_b = None if self.biases is None else self.biases[3 * self.d_model :]
        return F.linear(out, self.weights[3 * self.d_model :], o_b)


class _FFN(nn.Module):
    def __init__(self, d_model: int, use_bias: bool) -> None:
        super().__init__()
        self.in_proj = nn.Linear(d_model, 4 * d_model, bias=use_bias)
        self.out_proj = nn.Linear(4 * d_model, d_model, bias=use_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(F.relu(self.in_proj(x)))


class _Encoder(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.n_layers, self.pre_norm = int(cfg["n_layers"]), bool(cfg["pre_norm"])
        d_model, use_bias = int(cfg["d_model"]), not bool(cfg["no_transformer_bias"])
        d_graph = int(cfg["d_graphormer_params"])
        self.atts = nn.ModuleList([_MHA(d_model, int(cfg["n_heads"]), use_bias, d_graph) for _ in range(self.n_layers)])
        self.ffs = nn.ModuleList([_FFN(d_model, use_bias) for _ in range(self.n_layers)])
        self.scales = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(self.n_layers * 2 + int(self.pre_norm))])

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, ff: torch.Tensor | None, sum_bias: torch.Tensor | None
    ) -> torch.Tensor:
        for idx in range(self.n_layers):
            x = x + self.atts[idx](self.scales[2 * idx](x) if self.pre_norm else x, mask, ff, sum_bias)
            if not self.pre_norm:
                x = self.scales[2 * idx](x)
            x = x + self.ffs[idx](self.scales[2 * idx + 1](x) if self.pre_norm else x)
            if not self.pre_norm:
                x = self.scales[2 * idx + 1](x)
        return self.scales[-1](x) if self.pre_norm else x


class DreaMSBackbone(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.cfg, self.max_mz, self.d_model = dict(cfg), float(cfg["max_mz"]), int(cfg["d_model"])
        self.graphormer_mz_diffs, self.d_graph = bool(cfg["graphormer_mz_diffs"]), int(cfg["d_graphormer_params"])
        self.fourier_enc = FourierFeatures(int(cfg["fourier_num_freqs"]))
        self.ff_fourier = _MLP(
            2 * int(cfg["fourier_num_freqs"]), int(cfg["ff_fourier_d"]),
            int(cfg["d_fourier"]), int(cfg["ff_fourier_depth"]), bias=bool(cfg["ffs_bias"]),
        )
        self.ff_peak = _MLP(2, int(cfg["d_peak"]), int(cfg["d_peak"]), int(cfg["ff_peak_depth"]), bool(cfg["ffs_bias"]))
        self.transformer_encoder = _Encoder(cfg)

    def forward(self, spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask = spec[:, :, 0] == 0
        scale = torch.tensor([self.max_mz, 1.0], device=spec.device, dtype=spec.dtype)
        ff = self.ff_fourier(self.fourier_enc(spec[..., :1]))
        hidden = torch.cat((self.ff_peak(spec / scale), ff), dim=-1)
        sum_bias = None
        if self.graphormer_mz_diffs and self.d_graph == 0:
            s = ff.sum(dim=-1)
            sum_bias = (s.unsqueeze(2) - s.unsqueeze(1)).unsqueeze(1)
        return self.transformer_encoder(hidden, mask, ff, sum_bias), mask


class _Stub:
    def __init__(self, *a: Any, **kw: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)


class _Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        try:
            return super().find_class(module, name)
        except Exception:
            return _Stub


class _StubPickle:
    Unpickler = _Unpickler
    UnpicklingError = pickle.UnpicklingError
    load = staticmethod(lambda f, **kw: _Unpickler(f).load())


def load_dreams_backbone(ckpt_path: Path) -> tuple[DreaMSBackbone, dict[str, Any]]:
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False, pickle_module=_StubPickle)
    sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    max_mz = float(raw.get("max_mz", 1000.0)) if isinstance(raw, dict) else 1000.0
    ff_w = sorted((int(k.split(".")[2]), sd[k].shape) for k in sd if k.startswith("ff_fourier.ff.") and ".weight" in k)
    n_layers = sum(1 for k in sd if k.startswith("transformer_encoder.atts.") and k.endswith(".weights"))
    n_scales = sum(1 for k in sd if k.startswith("transformer_encoder.scales.") and k.endswith(".weight"))
    d_peak, d_fourier = int(sd["ff_peak.ff.0.weight"].shape[0]), int(ff_w[-1][1][0])
    gk = "transformer_encoder.atts.0.lin_graphormer.weight"
    d_graph = int(sd[gk].shape[1]) if gk in sd else 0
    cfg: dict[str, Any] = {
        "max_mz": max_mz, "fourier_num_freqs": int(sd["fourier_enc.b"].shape[1]),
        "d_peak": d_peak, "d_fourier": d_fourier, "d_model": d_peak + d_fourier,
        "ff_peak_depth": sum(1 for k in sd if k.startswith("ff_peak.ff.") and k.endswith(".weight")),
        "ff_fourier_depth": len(ff_w), "ff_fourier_d": int(ff_w[0][1][0]),
        "ffs_bias": "ff_peak.ff.0.bias" in sd, "n_layers": n_layers, "n_heads": 8,
        "pre_norm": n_scales == 2 * n_layers + 1, "no_transformer_bias": "transformer_encoder.atts.0.biases" not in sd,
        "graphormer_mz_diffs": True, "d_graphormer_params": d_graph,
    }
    model = DreaMSBackbone(cfg)
    expected = set(model.state_dict())
    model.load_state_dict({k: v for k, v in sd.items() if k in expected}, strict=True)
    return model, cfg


def _tanimoto(p: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    dot = (p.unsqueeze(1) * c).sum(dim=-1)
    return dot / ((p * p).sum(dim=-1, keepdim=True) + (c * c).sum(dim=-1) - dot).clamp_min(1e-6)


class MassSpecReadout(nn.Module):
    def __init__(self, d_model: int = 1024, fp_dim: int = N_FP_BITS, hid: int = 2048, dropout: float = 0.35):
        super().__init__()
        self.in_norm = nn.LayerNorm(d_model * 2)
        self.fc1, self.norm1 = nn.Linear(d_model * 2, hid), nn.LayerNorm(hid)
        self.fc2, self.norm2 = nn.Linear(hid, hid), nn.LayerNorm(hid)
        self.drop, self.head = nn.Dropout(dropout), nn.Linear(hid, fp_dim)
        self.w_bayes, self.w_tani, self.w_cos = (nn.Parameter(torch.tensor(v)) for v in (0.25, 12.0, 12.0))

    def pool(self, states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = (~mask[:, 1:]).float()
        mean_p = (states[:, 1:].float() * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1.0)
        return torch.cat((states[:, 0].float(), mean_p), dim=-1)

    def encode_spectrum(self, pooled: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.fc1(self.in_norm(pooled))))
        h = h + self.drop(F.gelu(self.norm2(self.fc2(self.drop(h)))))
        return self.head(h)

    def score_candidates(self, fp_logits: torch.Tensor, cand_fps: torch.Tensor) -> torch.Tensor:
        fl = fp_logits.float().clamp(-12.0, 12.0)
        p = torch.sigmoid(fl)
        bayes = (fl.unsqueeze(1) * cand_fps).sum(dim=-1) / cand_fps.sum(dim=-1).clamp_min(1.0).sqrt()
        cos = (F.normalize(p, dim=-1).unsqueeze(1) * F.normalize(cand_fps, dim=-1)).sum(dim=-1)
        return self.w_bayes * bayes + self.w_tani * _tanimoto(p, cand_fps) + self.w_cos * cos


def build_spectrum_tensor(
    precursor_mz: float, peaks: list[tuple[float, float]], max_peaks: int = MAX_PEAKS
) -> tuple[torch.Tensor, int]:
    """Encode (precursor_mz, [(mz, intensity), ...]) into DreaMS [1, max_peaks+1, 2] input tensor."""
    arr = np.zeros((1, max_peaks + 1, 2), dtype=np.float32)
    arr[0, 0, 0] = float(precursor_mz)
    arr[0, 0, 1] = 1.1
    valid = [(float(mz), float(it)) for mz, it in peaks if mz > 0 and it > 0]
    if not valid:
        return torch.from_numpy(arr), 1
    max_it = max(it for _, it in valid)
    valid.sort(key=lambda x: -x[1])
    keep = sorted(valid[:max_peaks], key=lambda x: x[0])
    for i, (mz, it) in enumerate(keep, start=1):
        arr[0, i, 0] = mz
        arr[0, i, 1] = it / max_it
    return torch.from_numpy(arr), 1 + len(keep)


def compute_candidate_fingerprints(candidates: dict[str, str]) -> torch.Tensor:
    """Compute [1, 8, 4263] float32 fingerprints (4096-bit Morgan r=2 + 167-bit MACCS) via RDKit."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    fps = np.zeros((1, len(LABELS), N_FP_BITS), dtype=np.float32)
    for idx, label in enumerate(LABELS):
        mol = Chem.MolFromSmiles(candidates[label])
        if mol is None:
            raise ValueError(f"Invalid candidate SMILES for {label}: {candidates[label]}")
        m_arr = np.zeros((4096,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), m_arr)
        maccs_arr = np.zeros((167,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), maccs_arr)
        fps[0, idx, :4096] = m_arr
        fps[0, idx, 4096:] = maccs_arr
    return torch.from_numpy(fps)


@torch.inference_mode()
def encode_msms_example(
    backbone: DreaMSBackbone,
    readout: MassSpecReadout,
    temperature: float,
    standardization: dict[str, Any],
    precursor_mz: float,
    peaks: list[tuple[float, float]],
    candidates: dict[str, str],
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return standardized peak states [L, 1024] (float16) and calibrated side probabilities [8] (float32)."""
    dev = torch.device(device)
    spec, length = build_spectrum_tensor(precursor_mz, peaks)
    cand_fps = compute_candidate_fingerprints(candidates).to(dev)
    states, mask = backbone(spec.to(dev))
    fp_logits = readout.encode_spectrum(readout.pool(states, mask))
    logits = readout.score_candidates(fp_logits, cand_fps)[0]
    side = (logits.float() / float(temperature)).softmax(dim=-1).cpu().to(torch.float32)
    mean = torch.tensor(standardization["mean"], dtype=torch.float32)
    scale = torch.tensor(standardization["scale"], dtype=torch.float32)
    tokens = ((states[0, :length].float().cpu() - mean) / scale).to(torch.float16)
    return tokens, side
