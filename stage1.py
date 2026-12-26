"""Paired scorer-only distillation on a shared frozen token encoder."""

import hashlib
import json
import time
from pathlib import Path
import torch
from teacher import distribution_kl


def shared_digest(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if name.startswith("parser."):
            continue
        tensor = value.detach().cpu().contiguous()
        h.update(name.encode() + b"\0")
        h.update(str(tensor.dtype).encode() + b"\0")
        h.update(json.dumps(list(tensor.shape)).encode() + b"\0")
        h.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def raw(model, hidden, valid, examples):
    if hasattr(model.parser, "core"):
        return model.parser.core.raw_probabilities(hidden, valid, examples)
    return model.parser.raw_probabilities(hidden)


def distill_pair(
    models, inputs, examples, targets, target_mask, output_dir, *, resume=None, wall_limit_seconds
):

    if set(models) != {"B", "C"}:
        raise ValueError("Exactly the same-teacher B/C pair is required")
    if tuple(inputs.shape) != (1000, 2048) or not all(
        t.shape == inputs.shape for t in (examples, targets, target_mask)
    ):
        raise ValueError("Frozen Stage-1 geometry mismatch")
    if not target_mask.any(-1).all() or not ((targets * target_mask).sum(-1) > 0).all():
        raise ValueError("Invalid paired supervision schedule; resolve before any optimizer step")
    output_dir = Path(output_dir)
    if (output_dir / "FINAL.json").exists():
        raise FileExistsError("Final Stage-1 already exists")
    output_dir.mkdir(parents=True, exist_ok=True)
    before = {k: shared_digest(m) for k, m in models.items()}
    if before["B"] != before["C"]:
        raise ValueError("Shared initial scaffold differs")
    for model in models.values():
        model.eval()
        model.requires_grad_(False)
        model.parser.requires_grad_(True)
    optimizers = {
        k: torch.optim.AdamW(
            m.parser.parameters(), lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0
        )
        for k, m in models.items()
    }
    generator = torch.Generator().manual_seed(42)
    order = torch.cat([torch.randperm(1000, generator=generator) for _ in range(4)])
    order_hash = hashlib.sha256(order.numpy().tobytes()).hexdigest()
    start = 0
    if resume is not None:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["order_sha256"] != order_hash or saved["shared_hashes"] != before:
            raise ValueError("Resume lineage mismatch")
        for name in models:
            models[name].parser.load_state_dict(saved["scorers"][name])
            optimizers[name].load_state_dict(saved["optimizers"][name])
        start = int(saved["step"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
    device = next(models["B"].parameters()).device
    if device.type != "cuda" or next(models["C"].parameters()).device != device:
        raise ValueError("Both models must be on the same CUDA device")
    positions = torch.arange(2048, device=device).view(1, -1)
    started = time.monotonic()
    records = []
    for step in range(start, 500):
        if time.monotonic() - started > wall_limit_seconds:
            raise TimeoutError("Distillation wall time limit reached")
        totals = {k: 0.0 for k in models}
        for opt in optimizers.values():
            opt.zero_grad(set_to_none=True)
        for micro in range(8):
            index = int(order[step * 8 + micro])
            ids = inputs[index : index + 1].to(device=device, dtype=torch.long)
            ex = examples[index : index + 1].to(device)
            valid = torch.ones_like(ids, dtype=torch.bool)
            target = targets[index : index + 1].to(device)
            mask = target_mask[index : index + 1].to(device)
            # Shared encoder is frozen and byte-identical; its computation is reused by both arms.
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = models["B"].encode_tokens(ids, valid, positions)
            for name, model in models.items():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = distribution_kl(raw(model, hidden, valid, ex), target, mask)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite distillation loss")
                (loss / 8).backward()
                totals[name] += float(loss.detach()) / 8
        for name, model in models.items():
            if any(
                p.grad is not None
                for n, p in model.named_parameters()
                if not n.startswith("parser.")
            ):
                raise RuntimeError("Stage-1 gradient escaped scorer")
            norm = torch.nn.utils.clip_grad_norm_(model.parser.parameters(), 1)
            if not torch.isfinite(norm):
                raise FloatingPointError("Nonfinite scorer gradient")
            lr = 1e-4 * (step + 1) / 50 if step < 50 else 1e-4 * max((500 - step - 1) / 450, 0)
            for group in optimizers[name].param_groups:
                group["lr"] = lr
            optimizers[name].step()
        records.append({"step": step + 1, "alignment_losses": totals, "learning_rate": lr})
        if (step + 1) % 100 == 0:
            checkpoint = output_dir / f"checkpoint-{step+1:04d}.pt"
            if checkpoint.exists():
                raise FileExistsError("Refuse checkpoint overwrite")
            torch.save(
                {
                    "step": step + 1,
                    "order_sha256": order_hash,
                    "shared_hashes": before,
                    "scorers": {k: m.parser.state_dict() for k, m in models.items()},
                    "optimizers": {k: o.state_dict() for k, o in optimizers.items()},
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all(),
                },
                checkpoint,
            )
    after = {k: shared_digest(m) for k, m in models.items()}
    if before != after:
        raise RuntimeError("Stage-1 changed shared weights")
    result = {
        "status": "ENDPOINT_REACHED_NOT_SELECTED",
        "step": 500,
        "order_sha256": order_hash,
        "shared_hash_scheme": "name-NUL,dtype-NUL,shape-json-NUL,raw-bytes",
        "shared_hashes": after,
        "shared_scaffold_unchanged": True,
        "teacher_used_in_lm_training": False,
        "records_this_session": records,
        "elapsed_seconds_this_session": time.monotonic() - started,
        "encoder_reused_between_B_C": True,
    }
    (output_dir / "FINAL.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
