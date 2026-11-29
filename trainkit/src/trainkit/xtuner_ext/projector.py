"""The scientific projector that is trained, in the released `sage-projector-v1` state layout.

`atom_index` holds one learned identity per state position; `layers` is the released
LayerNorm/Linear/GELU/Linear stack. Parameter names equal the keys of the published
`projector.safetensors`, so a checkpoint loads strictly here and an export loads strictly in the
public `modeling_projector.build`. Only the released NEU06 arm is implemented: any spec field of
another arm is rejected instead of silently dropped.
"""

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.distributed.tensor import DTensor, Replicate
from torch.nn import functional as F

EXPORT_FORMAT = "sage-projector-v1"
UNSUPPORTED = ("discrete_sizes", "discrete_dim", "depth", "graph_layers", "side_dim", "context_layers",
               "readout_classes", "task_head_outputs", "output_scale", "stem_dims", "tokens")


def whole(tensor: torch.Tensor) -> torch.Tensor:
    """Unwrap an already replicated parameter; never mistake an FSDP shard for a weight."""
    if isinstance(tensor, DTensor):
        if not all(isinstance(placement, Replicate) for placement in tensor.placements):
            raise RuntimeError("the scientific projector parameter is sharded, not a world replica")
        return tensor.to_local()
    return tensor


class SciAtomProjector(nn.Module):
    def __init__(self, feature_dim: int, index_dim: int, max_atoms: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.output_dim = output_dim
        self.max_atoms = max_atoms
        self.atom_index = nn.Embedding(max_atoms, index_dim)
        width = feature_dim + index_dim
        self.layers = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden_dim), nn.GELU(),
                                    nn.Linear(hidden_dim, output_dim))

    def forward(self, values: torch.Tensor, atom_indices: torch.Tensor) -> torch.Tensor:
        if values.shape[0] != atom_indices.shape[0]:
            raise ValueError(f"{values.shape[0]} payload rows but {atom_indices.shape[0]} position identities")
        if values.shape[-1] != self.feature_dim:
            raise ValueError(f"payload width {values.shape[-1]} differs from {self.feature_dim}")
        # The parameters are FP32 world replicas (native PrecisionPolicy), so they arrive as
        # Replicate DTensors while the payload is a plain tensor. The functional calls below run on
        # the unwrapped local copies; autograd still routes the gradients back to the parameters.
        norm, up, down = self.layers[0], self.layers[1], self.layers[3]
        identity = F.embedding(atom_indices, whole(self.atom_index.weight))
        hidden = torch.cat([values.float(), identity], dim=-1)
        hidden = F.layer_norm(hidden, norm.normalized_shape, whole(norm.weight), whole(norm.bias), norm.eps)
        hidden = F.gelu(F.linear(hidden, whole(up.weight), whole(up.bias)))
        return F.linear(hidden, whole(down.weight), whole(down.bias))


def build(spec: dict[str, Any], output_dim: int) -> SciAtomProjector:
    if spec.get("kind") != "atom":
        raise ValueError(f"only the atom projector is implemented, got {spec.get('kind')!r}")
    if extra := [name for name in UNSUPPORTED if spec.get(name)]:
        raise ValueError(f"the released NEU06 arm has none of these: {extra}")
    return SciAtomProjector(int(spec["feature_dim"]), int(spec["index_dim"]), int(spec["max_atoms"]),
                            int(spec["hidden_dim"]), output_dim)


def random_state(spec: dict[str, Any], output_dim: int, seed: int) -> dict[str, torch.Tensor]:
    """A fresh native initialization under a recorded seed, built on a real device.

    The training model is constructed on the meta device, so `to_empty` leaves the projector holding
    uninitialized memory: the values have to be produced here. Building the same module on CPU runs
    PyTorch's own Embedding/LayerNorm/Linear initialization, which is the architecture's native one.
    """
    saved = torch.random.get_rng_state()
    try:
        torch.manual_seed(seed)
        module = build(spec, output_dim)
    finally:
        torch.random.set_rng_state(saved)
    state = {name: tensor.detach().clone() for name, tensor in module.state_dict().items()}
    if any(not torch.isfinite(tensor).all() for tensor in state.values()):
        raise ValueError("the fresh projector initialization is not finite")
    return state


def share_state(state: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    """Make rank zero's values authoritative so every replica starts from one initialization."""
    import torch.distributed as dist

    shared = {name: state[name].to(device=device, dtype=torch.float32) for name in sorted(state)}
    if dist.is_initialized():
        for name in sorted(shared):
            dist.broadcast(shared[name], src=0)
    return shared


def state_fingerprint(state: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Per-tensor summary used to show the replicas agree and the values are real."""
    return {name: {"shape": list(tensor.shape),
                   "sum": float(tensor.double().sum()),
                   "absmax": float(tensor.abs().max()),
                   "finite": bool(torch.isfinite(tensor).all())}
            for name, tensor in sorted(state.items())}


def read_state(weights: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    state: dict[str, torch.Tensor] = load_file(str(weights))
    return state


def load_state(projector: SciAtomProjector, state: dict[str, torch.Tensor]) -> None:
    """Copy a released checkpoint into the live parameters, FSDP replicas included."""
    missing = {name for name, _ in projector.named_parameters()} - set(state)
    if missing or set(state) - {name for name, _ in projector.named_parameters()}:
        raise ValueError(f"projector checkpoint does not match the runtime projector: {sorted(state)}")
    with torch.no_grad():
        for name, parameter in projector.named_parameters():
            value = state[name].to(dtype=torch.float32)
            local = whole(parameter)
            if tuple(local.shape) != tuple(value.shape):
                raise ValueError(f"{name}: checkpoint shape {tuple(value.shape)} != {tuple(local.shape)}")
            local.copy_(value.to(local.device))


def parameter_count(projector: SciAtomProjector) -> int:
    return sum(parameter.numel() for parameter in projector.parameters())


def export(projector: SciAtomProjector, directory: Path, config: dict[str, Any], provenance: dict[str, Any]) -> Path:
    """Write `projector.safetensors` and the EvalKit-compatible `config.json`."""
    from safetensors.torch import save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state = {}
    for name, parameter in projector.named_parameters():
        local = whole(parameter)
        state[name] = local.detach().to(device="cpu", dtype=torch.float32).contiguous()
    weights = directory / config["weights"]
    save_file(state, str(weights))
    spec = {**config, "format_version": EXPORT_FORMAT, "training": provenance}
    (directory / "config.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # GPU containers run as root while the submitting user reads the export.
    weights.chmod(0o644)
    (directory / "config.json").chmod(0o644)
    return directory
