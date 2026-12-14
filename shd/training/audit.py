"""Initialization, gradient, and exact frozen-state audits for controlled runs."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str, allow_nan=False))
    tmp.replace(path)


def state_digest(state) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def parameter_count(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if not trainable_only or p.requires_grad)


def set_training_phase(model: nn.Module, cfg, epoch: int) -> str:
    founder = getattr(model, "ecgfounder", None)
    branch_warmup = epoch <= getattr(cfg, "branch_warmup_epochs", 0)
    if branch_warmup and not getattr(model, "branch_heads", False):
        raise ValueError("Branch warmup requires explicit generalist and specialist prediction heads")
    if founder is None:
        return "branch_warmup_no_foundation_backbone" if branch_warmup else "no_foundation_backbone"
    permanent = getattr(founder, "permanently_frozen", False)
    if permanent and cfg.progressive_unfreeze_epochs:
        raise ValueError("Permanent freezing and progressive unfreezing are mutually exclusive")
    trainable = not permanent and epoch > cfg.progressive_unfreeze_epochs
    for param in founder.parameters():
        param.requires_grad_(trainable)
    founder.train(model.training and trainable)
    phase = "permanent_frozen" if permanent else ("finetuned" if trainable else "warmup_frozen")
    return f"branch_warmup_{phase}" if branch_warmup else phase


class RunAudit:
    module_names = ("ecgfounder", "local_branch", "ecg_proj", "resnet_proj", "generalist_norm", "specialist_norm", "generalist_head", "specialist_head", "prediction_gate", "gate", "gate_ecg", "gate_res", "concat_proj", "fusion_norm", "global_proj", "tabular_proj", "post_fusion_transformer", "head")

    def __init__(self, model: nn.Module, output_dir: Path, optimizer):
        self.output_dir = output_dir
        self.founder_initial = None
        founder = getattr(model, "ecgfounder", None)
        if founder is not None:
            self.founder_initial = {name: value.detach().cpu().clone() for name, value in founder.state_dict().items()}
        modules = {}
        for name in self.module_names:
            module = getattr(model, name, None)
            if module is not None:
                modules[name] = {
                    "sha256": state_digest(module.state_dict()),
                    "total_parameters": parameter_count(module),
                    "trainable_parameters": parameter_count(module, True),
                    "parameter_shapes": {n: list(p.shape) for n, p in module.named_parameters()},
                }
        self.initialization = {
            "branch_mode": getattr(model, "branch_mode", None),
            "fusion_mode": getattr(model, "fusion_mode", None),
            "prediction_fusion": getattr(model, "prediction_fusion", "feature"),
            "branch_heads": getattr(model, "branch_heads", False),
            "modules": modules,
            "component_initialization_seeds": getattr(model, "component_initialization_seeds", {}),
            "pretrained_load_report": getattr(founder, "pretrained_load_report", None),
            "specialist_initialization": "random" if getattr(model, "local_branch", None) is not None else "absent",
            "total_parameters": parameter_count(model),
            "trainable_parameters_initial_phase": parameter_count(model, True),
            "optimizer_groups": [
                {"name": group.get("name", str(i)), "configured_lr": group["lr"],
                 "weight_decay": group["weight_decay"], "parameters": sum(p.numel() for p in group["params"]),
                 "parameter_names": group.get("param_names", [])}
                for i, group in enumerate(optimizer.param_groups)
            ],
        }
        write_json(output_dir / "initialization_audit.json", self.initialization)
        self.frozen_checks = []
        self.gradient_checks = []

    def gradients(self, model: nn.Module, epoch: int, step: int, phase: str, *, allowed_inactive=None) -> None:
        allowed_inactive = set(allowed_inactive or ())
        result = {"epoch": epoch, "step": step, "phase": phase, "modules": {}}
        result["allowed_inactive_modules"] = sorted(allowed_inactive)
        for name in self.module_names:
            module = getattr(model, name, None)
            if module is None:
                continue
            trainable = parameter_count(module, True)
            gradients = [p.grad.detach() for p in module.parameters() if p.grad is not None]
            norm = float(torch.stack([torch.linalg.vector_norm(g.float()).square() for g in gradients]).sum().sqrt()) if gradients else 0.0
            if not math.isfinite(norm):
                raise RuntimeError(f"Non-finite gradients in {name}: epoch={epoch}, step={step}")
            if trainable and norm <= 0 and name not in allowed_inactive:
                raise RuntimeError(f"No active gradient in {name}: epoch={epoch}, step={step}")
            if not trainable and gradients:
                raise RuntimeError(f"Frozen module acquired gradients: {name}")
            result["modules"][name] = {"trainable_parameters": trainable, "tensors_with_grad": len(gradients), "gradient_l2": norm,
                                      "gradient_required": bool(trainable and name not in allowed_inactive)}
        known_ids = {id(p) for name in self.module_names if getattr(model, name, None) is not None
                     for p in getattr(model, name).parameters()}
        for name, param in model.named_parameters():
            if param.grad is not None and not torch.isfinite(param.grad).all():
                raise RuntimeError(f"Non-finite parameter gradient: {name}")
            if getattr(model, "branch_heads", False) and id(param) not in known_ids and param.requires_grad:
                raise RuntimeError(f"Trainable parameter has no explicit module audit: {name}")
        self.gradient_checks.append(result)
        with (self.output_dir / "gradient_audit.jsonl").open("a") as stream:
            stream.write(json.dumps(result, allow_nan=False) + "\n")
        print(f"[gradient-audit] epoch={epoch} step={step} phase={phase} passed", flush=True)

    def check_founder(self, model: nn.Module, where: str, require_unchanged: bool) -> dict:
        founder = getattr(model, "ecgfounder", None)
        if founder is None:
            return {"where": where, "present": False}
        current = {name: value.detach().cpu() for name, value in founder.state_dict().items()}
        changed = [name for name, value in current.items() if not torch.equal(value, self.founder_initial[name])]
        max_change = max((float((current[name].double() - self.founder_initial[name].double()).abs().max()) for name in changed), default=0.0)
        result = {"where": where, "present": True, "require_unchanged": require_unchanged,
                  "unchanged": not changed, "changed_tensor_count": len(changed),
                  "changed_keys": changed, "max_absolute_change": max_change,
                  "initial_sha256": self.initialization["modules"]["ecgfounder"]["sha256"],
                  "current_sha256": state_digest(current)}
        self.frozen_checks.append(result)
        write_json(self.output_dir / "freeze_audit.json", self.frozen_checks)
        if require_unchanged and changed:
            raise RuntimeError(f"Frozen ECGFounder changed at {where}: {changed[:5]}")
        return result

    def finish(self, model: nn.Module, best_epoch: int, phase: str) -> None:
        founder = self.check_founder(model, "best_checkpoint", phase.endswith(("permanent_frozen", "warmup_frozen")))
        if founder.get("present") and phase == "finetuned" and founder["unchanged"]:
            raise RuntimeError("Best checkpoint is marked finetuned but ECGFounder has not changed")
        write_json(self.output_dir / "implementation_audit.json", {
            "passed": True, "best_epoch": best_epoch, "best_phase": phase,
            "gradient_checks": len(self.gradient_checks), "founder": founder,
            "total_parameters": parameter_count(model),
            "trainable_parameters_best_phase": parameter_count(model, True),
            "validation_only": True,
        })
