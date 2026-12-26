from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import shutil
from collections.abc import Iterable
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor

from .model import HierarchicalConceptLM


def distributed_context() -> tuple[int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    return rank, world_size, local_rank


def component_parameter_groups(model: HierarchicalConceptLM, learning_rate: float, weight_decay: float):
    """Source-compatible optimizer grouping for heterogeneous widths.

    This interface permits future decoupled muP scaling. V1 deliberately uses
    one frozen LR recipe across groups because no project-specific muP proxy
    campaign has been authorized.
    """

    buckets: dict[str, list[nn.Parameter]] = {"token": [], "concept": [], "other_embedding": []}
    seen: set[int] = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or id(parameter) in seen:
            continue
        seen.add(id(parameter))
        if name.startswith(("encoder.", "decoder.", "final_norm.")):
            bucket = "token"
        elif name.startswith(("concept_transformer.", "concept_norm.", "smoother.")):
            bucket = "concept"
        else:
            bucket = "other_embedding"
        buckets[bucket].append(parameter)
    return [
        {
            "params": parameters,
            "lr": learning_rate,
            "weight_decay": weight_decay,
            "component_group": name,
        }
        for name, parameters in buckets.items()
        if parameters
    ]


def cosine_learning_rate(step: int, max_steps: int, warmup_steps: int, peak: float, minimum: float) -> float:
    if step < warmup_steps:
        return peak * (step + 1) / max(warmup_steps, 1)
    progress = min(max((step - warmup_steps) / max(max_steps - warmup_steps, 1), 0.0), 1.0)
    return minimum + 0.5 * (peak - minimum) * (1.0 + math.cos(math.pi * progress))


def gradient_norm(parameters: Iterable[nn.Parameter]) -> float:
    squares = []
    for parameter in parameters:
        if parameter.grad is not None:
            squares.append(parameter.grad.detach().float().pow(2).sum())
    if not squares:
        return 0.0
    return float(torch.stack(squares).sum().sqrt())


def module_gradient_norm(model: nn.Module, prefixes: tuple[str, ...]) -> float:
    return gradient_norm(
        parameter for name, parameter in model.named_parameters() if any(name.startswith(prefix) for prefix in prefixes)
    )


def sha256_file(path: str | Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: str | Path, value: object) -> None:
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def save_checkpoint(
    output_dir: Path,
    model: HierarchicalConceptLM,
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
    tokens_seen: int,
    rank: int,
    parser_generator: torch.Generator,
) -> None:
    checkpoint = output_dir / f"checkpoint-{step:08d}"
    checkpoint.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        torch.save(model.state_dict(), checkpoint / "model.pt")
        torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
        atomic_json(checkpoint / "state.json", {"step": step, "tokens_seen": tokens_seen})
    rng = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "parser": parser_generator.get_state(),
    }
    torch.save(rng, checkpoint / f"rng-rank{rank:03d}.pt")
    if dist.is_initialized():
        dist.barrier()


def load_checkpoint(
    checkpoint: Path,
    model: HierarchicalConceptLM,
    optimizer: torch.optim.Optimizer,
    rank: int,
    parser_generator: torch.Generator,
) -> tuple[int, int]:
    model.load_state_dict(torch.load(checkpoint / "model.pt", map_location="cpu", weights_only=True))
    optimizer.load_state_dict(torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True))
    state = json.loads((checkpoint / "state.json").read_text(encoding="utf-8"))
    rng = torch.load(checkpoint / f"rng-rank{rank:03d}.pt", map_location="cpu", weights_only=True)
    random.setstate(rng["python"])
    torch.set_rng_state(rng["torch_cpu"])
    if torch.cuda.is_available() and rng["torch_cuda"] is not None:
        torch.cuda.set_rng_state(rng["torch_cuda"])
    parser_generator.set_state(rng["parser"])
    return int(state["step"]), int(state["tokens_seen"])


def latest_checkpoint(output_dir: Path) -> Path | None:
    checkpoints = sorted(output_dir.glob("checkpoint-*"))
    return checkpoints[-1] if checkpoints else None


def prune_owned_checkpoints(
    output_dir: Path,
    *,
    keep_last: int,
    milestone_steps: set[int],
) -> list[str]:
    """Apply a predeclared retention policy only inside one owned run directory."""

    if keep_last < 1:
        return []
    resolved_output = output_dir.resolve()
    candidates: list[tuple[int, Path]] = []
    for path in output_dir.glob("checkpoint-*"):
        match = re.fullmatch(r"checkpoint-(\d{8})", path.name)
        if not match or not path.is_dir():
            continue
        resolved = path.resolve()
        if resolved.parent != resolved_output:
            raise RuntimeError(f"checkpoint retention escaped owned output: {resolved}")
        candidates.append((int(match.group(1)), path))
    candidates.sort()
    retained = {step for step, _ in candidates[-keep_last:]} | milestone_steps
    removed = []
    for step, path in candidates:
        if step in retained:
            continue
        shutil.rmtree(path)
        removed.append(path.name)
    return removed


def concept_length_statistics(lengths: Tensor, valid_mask: Tensor) -> dict[str, float]:
    values = lengths[valid_mask].float()
    if not values.numel():
        return {"concept_length_p10": 0.0, "concept_length_p50": 0.0, "concept_length_p90": 0.0}
    quantiles = torch.quantile(values, torch.tensor([0.1, 0.5, 0.9], device=values.device))
    return {
        "concept_length_p10": float(quantiles[0]),
        "concept_length_p50": float(quantiles[1]),
        "concept_length_p90": float(quantiles[2]),
    }
