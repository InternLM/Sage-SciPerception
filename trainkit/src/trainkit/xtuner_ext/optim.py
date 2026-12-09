"""Task-local optimizer grouping for raw SciTS encoder/projector joint training."""

from typing import Any

from pydantic import Field
from xtuner.v1.config import MuonConfig
from xtuner.v1.utils import log_rank0


class SciTSMuonConfig(MuonConfig):
    """Split native Muon groups into explicit encoder/projector components before the first step."""

    encoder_lr: float | None = Field(default=None, ge=0)

    def build(self, model) -> Any:
        optimizer = super().build(model)
        if not getattr(model.config, "ts_encoder_train", False):
            return optimizer

        names = {id(parameter): name for name, parameter in model.named_parameters()}
        expected = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
        assigned: set[int] = set()
        groups = []
        for original in optimizer.param_groups:
            for component in ("ts_encoder", "sci_projector"):
                params = [
                    parameter
                    for parameter in original["params"]
                    if names[id(parameter)].startswith(f"{component}.")
                ]
                if not params:
                    continue
                ids = {id(parameter) for parameter in params}
                if assigned & ids:
                    raise RuntimeError(f"parameters assigned to multiple optimizer groups: {component}")
                assigned |= ids
                group = dict(original)
                group["params"] = params
                group["component"] = component
                if component == "ts_encoder" and self.encoder_lr is not None:
                    group["lr"] = self.encoder_lr
                groups.append(group)
        if assigned != expected or {group["component"] for group in groups} != {
            "ts_encoder",
            "sci_projector",
        }:
            raise RuntimeError("raw SciTS joint training requires complete, disjoint encoder/projector groups")
        # No optimizer step/state exists yet. Preserve native dicts and ordering deterministically for DCP resume.
        optimizer.param_groups[:] = groups
        log_rank0.info(
            "Raw SciTS optimizer components: "
            + ", ".join(
                f"{group['component']}:{group.get('algorithm', 'muon')}"
                f"(tensors={len(group['params'])}, lr={group['lr']})"
                for group in groups
            )
        )
        return optimizer
