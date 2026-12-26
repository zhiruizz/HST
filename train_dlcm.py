#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import random
import signal
import time
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from dlcm_hst.config import ModelConfig
from dlcm_hst.data import (
    DeterministicPackedFineWeb,
    VerifiedRollingPackedFineWeb,
    collate_packed,
)
from dlcm_hst.model import HierarchicalConceptLM
from dlcm_hst.segmentation import global_mean
from dlcm_hst.training import (
    atomic_json,
    component_parameter_groups,
    concept_length_statistics,
    cosine_learning_rate,
    distributed_context,
    latest_checkpoint,
    load_checkpoint,
    module_gradient_norm,
    prune_owned_checkpoints,
    save_checkpoint,
    sha256_file,
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--data-glob", default="*.parquet")
    parser.add_argument("--data-order-manifest", default="")
    parser.add_argument("--data-order-canonical-sha256", default="")
    parser.add_argument("--rolling-base-url", default="")
    parser.add_argument("--rolling-cache-dir", default="")
    parser.add_argument("--rolling-prefetched-only", action="store_true")
    parser.add_argument("--rolling-wait-seconds", type=int, default=0)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--shared-init", default="")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=2_000_000_000)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--loss-chunk-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260817)
    parser.add_argument("--parser-seed", type=int, default=20260818)
    parser.add_argument("--shard-start", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=14)
    parser.add_argument("--resume", default="")
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--launch-authorization", default="")
    parser.add_argument("--parser-init", default="")
    parser.add_argument(
        "--parser-init-role",
        choices=("stage1_distilled", "random_no_distill"),
        default="stage1_distilled",
    )
    parser.add_argument("--diagnostic-threshold", type=float, default=0.3867187798023224)
    parser.add_argument("--keep-last-checkpoints", type=int, default=0)
    parser.add_argument("--milestone-steps", default="")
    return parser.parse_args()


STRICT_AUTHORIZATION_KEY = "strict_training_arguments_v1"

# This is deliberately the command-line contract, rather than a second set of
# model defaults.  A strict authorization artifact must spell out every field
# below; values are compared after argparse has applied its normal parsing.
# The endpoint is represented by ``optimizer_steps`` because ``max_steps=0``
# means that train_dlcm derives the step count from the token endpoint.
STRICT_RUNTIME_REQUIRED_FIELDS = (
    "world_size",
    "sequence_length",
    "tokenizer_path",
    "data_dir",
    "data_glob",
    "output_dir",
    "data_order_manifest",
    "data_order_canonical_sha256",
    "rolling_base_url",
    "rolling_cache_dir",
    "rolling_prefetched_only",
    "rolling_wait_seconds",
    "batch_size",
    "grad_accum_steps",
    "max_tokens",
    "max_steps",
    "optimizer_steps",
    "learning_rate",
    "min_learning_rate",
    "weight_decay",
    "warmup_steps",
    "max_grad_norm",
    "log_interval",
    "save_interval",
    "loss_chunk_size",
    "seed",
    "parser_seed",
    "shard_start",
    "num_shards",
    "resume",
    "auto_resume",
    "bf16",
    "smoke_only",
    "parser_init_role",
    "diagnostic_threshold",
    "keep_last_checkpoints",
    "milestone_steps",
)

_STRICT_ALIASES: dict[str, tuple[str, ...]] = {
    "sequence_length": ("sequence_length", "max_seq_len", "training_sequence_length"),
    "tokenizer_path": ("tokenizer_path", "tokenizer"),
    "data_dir": ("data_dir", "data_root"),
    "output_dir": ("output_dir", "run_output_dir"),
    "data_order_manifest": ("data_order_manifest", "manifest"),
    "data_order_canonical_sha256": (
        "data_order_canonical_sha256",
        "canonical_json_sha256",
        "canonical_sha256",
    ),
    "rolling_cache_dir": ("rolling_cache_dir", "rolling_cache"),
    "grad_accum_steps": (
        "grad_accum_steps",
        "gradient_accumulation_steps",
        "gradient_accumulation",
    ),
    "max_tokens": ("max_tokens", "processed_token_target", "endpoint_tokens"),
    "optimizer_steps": ("optimizer_steps", "endpoint_steps"),
    "min_learning_rate": ("min_learning_rate", "minimum_learning_rate"),
    "max_grad_norm": ("max_grad_norm", "maximum_gradient_norm"),
    "log_interval": ("log_interval", "logging_interval_steps"),
    "save_interval": ("save_interval", "checkpoint_interval_steps", "checkpoint_interval"),
    "seed": ("seed", "train_seed", "full_training_seed"),
    "parser_seed": ("parser_seed", "parser_sampling_seed"),
    "keep_last_checkpoints": ("keep_last_checkpoints", "keep_latest"),
    "milestone_steps": ("milestone_steps", "milestones"),
    "parser_init_role": ("parser_init_role", "role"),
    "data_order_manifest_sha256": (
        "data_order_manifest_sha256",
        "manifest_worktree_raw_sha256",
        "manifest_sha256",
    ),
    "config_sha256": ("config_sha256", "config_raw_sha256", "architecture_config_sha256"),
    "shared_init_sha256": (
        "shared_init_sha256",
        "common_init_sha256",
        "shared_step0_sha256",
    ),
    "parser_init_sha256": ("parser_init_sha256", "stage1_indexer_sha256"),
    "exact_unique_parameters": (
        "exact_unique_parameters",
        "parameter_count",
        "total_parameters",
    ),
}

_STRICT_SECTION_NAMES = (
    "runtime",
    "arguments",
    "training",
    "data",
    "rolling",
    "endpoint",
    "hyperparameters",
    "optimizer",
    "scheduler",
    "data_order",
    "initialization",
    "architecture",
    "hashes",
)


def _strict_payload(authorization: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Return the opt-in contract, or ``None`` for legacy authorizations."""

    payload = authorization.get(STRICT_AUTHORIZATION_KEY)
    if payload is None:
        return None
    if not isinstance(payload, Mapping):
        raise RuntimeError(f"{STRICT_AUTHORIZATION_KEY} must be a JSON object")
    version = payload.get("version", 1)
    if version not in (1, "1", "v1"):
        raise RuntimeError(f"unsupported {STRICT_AUTHORIZATION_KEY} version: {version!r}")
    if payload.get("status", "PASS") != "PASS":
        raise RuntimeError(f"{STRICT_AUTHORIZATION_KEY} status is not PASS")
    return payload


def _strict_sections(authorization: Mapping[str, Any], payload: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    """Search the strict block and its named sections without silently merging conflicts."""

    sections: list[Mapping[str, Any]] = [payload]
    # Existing project manifests put training/data/init values in named
    # sections.  Keeping the outer authorization as a fallback lets a strict
    # block coexist with the legacy metadata fields while still requiring one
    # unambiguous value for each field.
    for source in (payload, authorization):
        for name in _STRICT_SECTION_NAMES:
            value = source.get(name)
            if isinstance(value, Mapping) and value not in sections:
                sections.append(value)
    if authorization not in sections:
        sections.append(authorization)
    return tuple(sections)


def _strict_value(
    authorization: Mapping[str, Any],
    payload: Mapping[str, Any],
    key: str,
    *,
    required: bool = True,
) -> Any:
    aliases = _STRICT_ALIASES.get(key, (key,))
    found: list[tuple[str, Any]] = []
    for section_index, section in enumerate(_strict_sections(authorization, payload)):
        for alias in aliases:
            if alias in section:
                found.append((f"section[{section_index}].{alias}", section[alias]))
    if not found:
        if required:
            raise RuntimeError(f"{STRICT_AUTHORIZATION_KEY} is missing required field {key!r}")
        return None
    first = found[0][1]
    for location, value in found[1:]:
        if type(value) is not type(first) or value != first:
            raise RuntimeError(
                f"{STRICT_AUTHORIZATION_KEY} has conflicting values for {key!r}: "
                f"{found[0][0]}={first!r}, {location}={value!r}"
            )
    return first


def _canonical_milestones(value: Any) -> str:
    if isinstance(value, str):
        return ",".join(part.strip() for part in value.split(",") if part.strip())
    if isinstance(value, (list, tuple)):
        return ",".join(str(int(item)) for item in value)
    raise RuntimeError(f"strict milestone_steps must be a string or integer list, got {value!r}")


def _strict_runtime_values(args: argparse.Namespace, cfg: ModelConfig, world_size: int) -> dict[str, Any]:
    tokens_per_step = args.batch_size * cfg.max_seq_len * args.grad_accum_steps * world_size
    optimizer_steps = args.max_steps or math.ceil(args.max_tokens / tokens_per_step)
    return {
        "world_size": world_size,
        "sequence_length": cfg.max_seq_len,
        "tokenizer_path": args.tokenizer_path,
        "data_dir": args.data_dir,
        "data_glob": args.data_glob,
        "output_dir": args.output_dir,
        "data_order_manifest": args.data_order_manifest,
        "data_order_canonical_sha256": args.data_order_canonical_sha256,
        "rolling_base_url": args.rolling_base_url,
        "rolling_cache_dir": args.rolling_cache_dir,
        "rolling_prefetched_only": args.rolling_prefetched_only,
        "rolling_wait_seconds": args.rolling_wait_seconds,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "max_tokens": args.max_tokens,
        "max_steps": args.max_steps,
        "optimizer_steps": optimizer_steps,
        "learning_rate": args.learning_rate,
        "min_learning_rate": args.min_learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "max_grad_norm": args.max_grad_norm,
        "log_interval": args.log_interval,
        "save_interval": args.save_interval,
        "loss_chunk_size": args.loss_chunk_size,
        "seed": args.seed,
        "parser_seed": args.parser_seed,
        "shard_start": args.shard_start,
        "num_shards": args.num_shards,
        "resume": args.resume,
        "auto_resume": args.auto_resume,
        "bf16": args.bf16,
        "smoke_only": args.smoke_only,
        "parser_init_role": args.parser_init_role,
        "diagnostic_threshold": args.diagnostic_threshold,
        "keep_last_checkpoints": args.keep_last_checkpoints,
        "milestone_steps": _canonical_milestones(args.milestone_steps),
    }


def strict_authorization_enabled(authorization: Mapping[str, Any]) -> bool:
    return STRICT_AUTHORIZATION_KEY in authorization


def strict_expected_value(
    authorization: Mapping[str, Any],
    key: str,
    *,
    required: bool = True,
) -> Any:
    payload = _strict_payload(authorization)
    if payload is None:
        return None
    return _strict_value(authorization, payload, key, required=required)


def _validate_strict_launch(
    args: argparse.Namespace,
    cfg: ModelConfig,
    world_size: int,
    authorization: Mapping[str, Any],
) -> None:
    payload = _strict_payload(authorization)
    if payload is None:
        return
    expected_parser = _strict_value(authorization, payload, "parser_type")
    if expected_parser != cfg.parser_type:
        raise RuntimeError(
            f"{STRICT_AUTHORIZATION_KEY} parser_type mismatch: expected {expected_parser!r}, "
            f"runtime {cfg.parser_type!r}"
        )
    expected_visibility = _strict_value(authorization, payload, "visibility_rule")
    if expected_visibility != cfg.visibility_rule:
        raise RuntimeError(
            f"{STRICT_AUTHORIZATION_KEY} visibility_rule mismatch: expected {expected_visibility!r}, "
            f"runtime {cfg.visibility_rule!r}"
        )
    for hash_key, path in (
        ("config_sha256", Path(args.config)),
        ("shared_init_sha256", Path(args.shared_init)),
        ("parser_init_sha256", Path(args.parser_init)),
    ):
        expected = _strict_value(authorization, payload, hash_key)
        if not isinstance(expected, str) or len(expected) != 64:
            raise RuntimeError(f"{STRICT_AUTHORIZATION_KEY} {hash_key} must be a SHA256 hex string")
        try:
            actual = sha256_file(path)
        except (FileNotFoundError, OSError) as exc:
            raise RuntimeError(f"strict launch artifact is missing for {hash_key}: {path}") from exc
        if actual != expected.lower():
            raise RuntimeError(f"{STRICT_AUTHORIZATION_KEY} {hash_key} mismatch")

    manifest_path = args.data_order_manifest
    expected_manifest_hash = _strict_value(
        authorization,
        payload,
        "data_order_manifest_sha256",
    )
    if not manifest_path:
        raise RuntimeError(f"{STRICT_AUTHORIZATION_KEY} requires data_order_manifest")
    if not isinstance(expected_manifest_hash, str) or len(expected_manifest_hash) != 64:
        raise RuntimeError(
            f"{STRICT_AUTHORIZATION_KEY} data_order_manifest_sha256 must be a SHA256 hex string"
        )
    if sha256_file(Path(manifest_path)) != expected_manifest_hash.lower():
        raise RuntimeError(f"{STRICT_AUTHORIZATION_KEY} data_order_manifest_sha256 mismatch")

    actual_values = _strict_runtime_values(args, cfg, world_size)
    mismatches: dict[str, dict[str, Any]] = {}
    for key in STRICT_RUNTIME_REQUIRED_FIELDS:
        expected = _strict_value(authorization, payload, key)
        if key == "milestone_steps":
            expected = _canonical_milestones(expected)
        actual = actual_values[key]
        if type(expected) is not type(actual) or expected != actual:
            mismatches[key] = {"expected": expected, "actual": actual}
    optional_actual = {"fixed_stride": cfg.fixed_stride}
    for key, actual in optional_actual.items():
        expected = _strict_value(authorization, payload, key, required=False)
        if expected is not None and (type(expected) is not type(actual) or expected != actual):
            mismatches[key] = {"expected": expected, "actual": actual}
    if mismatches:
        raise RuntimeError(f"{STRICT_AUTHORIZATION_KEY} runtime mismatch: {mismatches}")


def validate_launch_scope(
    args: argparse.Namespace,
    cfg: ModelConfig,
    world_size: int = 1,
    authorization: Mapping[str, Any] | None = None,
) -> None:
    if cfg.visibility_rule != "completed_only":
        raise RuntimeError(
            "training is restricted to visibility_rule='completed_only'; "
            "paper_literal_reference is audit-only"
        )
    if args.smoke_only:
        if not 0 < args.max_steps <= 20:
            raise RuntimeError("--smoke-only requires an explicit --max-steps between 1 and 20")
        return
    if not args.launch_authorization:
        raise RuntimeError("formal training requires a frozen launch-authorization artifact")
    authorization_path = Path(args.launch_authorization)
    if authorization is None:
        authorization = json.loads(authorization_path.read_text(encoding="utf-8"))
    if authorization.get("status") != "PASS":
        raise RuntimeError("launch authorization status is not PASS")
    # Strict controls own the complete contract, including parser identity and
    # visibility.  Do this before the legacy defaults below so a nested strict
    # block cannot be accidentally interpreted as a legacy DLCM authorization.
    if strict_authorization_enabled(authorization):
        _validate_strict_launch(args, cfg, world_size, authorization)
        return
    if authorization.get("visibility_rule") != cfg.visibility_rule:
        raise RuntimeError("launch authorization does not match the configured visibility rule")
    authorized_parser = authorization.get("parser_type", "dlcm")
    if authorized_parser != cfg.parser_type:
        raise RuntimeError("launch authorization parser identity mismatch")
    if cfg.parser_type in {"hst_indexer", "fixed_r4_shadow_indexer"}:
        authorized_role = authorization.get("parser_init_role", "stage1_distilled")
        if authorized_role != args.parser_init_role:
            raise RuntimeError("launch authorization parser initialization role mismatch")
    if cfg.parser_type == "fixed_r4_shadow_indexer":
        required = {
            "data_order_manifest": args.data_order_manifest,
            "data_order_canonical_sha256": args.data_order_canonical_sha256,
            "rolling_base_url": args.rolling_base_url,
            "rolling_cache_dir": args.rolling_cache_dir,
        }
        missing = sorted(name for name, value in required.items() if not value)
        if missing:
            raise RuntimeError(f"formal Fixed-R4 shadow training requires rolling data fields: {missing}")
        if authorization.get("data_order_canonical_sha256") != args.data_order_canonical_sha256:
            raise RuntimeError("launch authorization data-order canonical hash mismatch")
        if authorization.get("rolling_base_url") != args.rolling_base_url:
            raise RuntimeError("launch authorization rolling source mismatch")
        if int(authorization.get("processed_token_target", -1)) != args.max_tokens:
            raise RuntimeError("launch authorization token endpoint mismatch")
        if authorization.get("rolling_prefetched_only") is not args.rolling_prefetched_only:
            raise RuntimeError("launch authorization prefetch mode mismatch")
        if int(authorization.get("rolling_wait_seconds", -1)) != args.rolling_wait_seconds:
            raise RuntimeError("launch authorization prefetch wait mismatch")


def main() -> None:
    args = arguments()
    rank, world_size, local_rank = distributed_context()
    if not torch.cuda.is_available():
        raise RuntimeError("formal DLCM training requires CUDA")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    cfg = ModelConfig.from_json(args.config)
    authorization = {}
    if not args.smoke_only:
        authorization = json.loads(
            Path(args.launch_authorization).read_text(encoding="utf-8")
        )
    validate_launch_scope(args, cfg, world_size=world_size, authorization=authorization)
    if (
        cfg.parser_type == "fixed_r4_shadow_indexer"
        and not args.smoke_only
        and not strict_authorization_enabled(authorization)
    ):
        expected_values = {
            "world_size": (world_size, 1),
            "batch_size": (args.batch_size, 1),
            "grad_accum_steps": (args.grad_accum_steps, 8),
            "max_steps": (args.max_steps, 0),
            "seed": (args.seed, 20260817),
            "parser_seed": (args.parser_seed, 20260818),
            "num_shards": (args.num_shards, 14),
            "shard_start": (args.shard_start, 0),
            "bf16": (args.bf16, True),
            "learning_rate": (args.learning_rate, 3e-4),
            "min_learning_rate": (args.min_learning_rate, 3e-5),
            "weight_decay": (args.weight_decay, 0.1),
            "warmup_steps": (args.warmup_steps, 500),
            "max_grad_norm": (args.max_grad_norm, 1.0),
            "loss_chunk_size": (args.loss_chunk_size, 128),
            "save_interval": (args.save_interval, 500),
            "keep_last_checkpoints": (args.keep_last_checkpoints, 1),
            "milestone_steps": (args.milestone_steps, "61035,122070"),
            "auto_resume": (args.auto_resume, True),
            "parser_init_role": (args.parser_init_role, "stage1_distilled"),
            "diagnostic_threshold": (args.diagnostic_threshold, 0.3867187798023224),
        }
        mismatches = {
            name: {"actual": actual, "expected": expected}
            for name, (actual, expected) in expected_values.items()
            if actual != expected
        }
        if mismatches:
            raise RuntimeError(f"Fixed-R4 frozen training arguments differ: {mismatches}")
        required_paths = {
            "shared_init": args.shared_init,
            "parser_init": args.parser_init,
            "data_order_manifest": args.data_order_manifest,
        }
        if any(not value for value in required_paths.values()):
            raise RuntimeError(f"Fixed-R4 frozen input path is missing: {required_paths}")
        file_expectations = {
            "config_sha256": (Path(args.config), authorization.get("config_sha256")),
            "shared_init_sha256": (Path(args.shared_init), authorization.get("shared_init_sha256")),
            "parser_init_sha256": (Path(args.parser_init), authorization.get("parser_init_sha256")),
        }
        for label, (path, expected) in file_expectations.items():
            if not isinstance(expected, str) or sha256_file(path) != expected:
                raise RuntimeError(f"Fixed-R4 launch {label} mismatch")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path, local_files_only=True, trust_remote_code=False
    )
    if tokenizer.eos_token_id is None or len(tokenizer) != cfg.vocab_size:
        raise ValueError(f"tokenizer mismatch: eos={tokenizer.eos_token_id} vocab={len(tokenizer)}")

    model = HierarchicalConceptLM(cfg)
    if args.shared_init:
        shared = torch.load(args.shared_init, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(shared, strict=False)
        if unexpected or any(not name.startswith("parser.") for name in missing):
            raise RuntimeError(f"shared init mismatch: missing={missing} unexpected={unexpected}")
    if cfg.parser_type in {"hst_indexer", "fixed_r4_shadow_indexer"}:
        if not args.parser_init:
            raise RuntimeError("HST/indexer-shadow training requires an explicitly frozen scorer initialization")
        if not args.smoke_only:
            expected_parser_hash = authorization.get("parser_init_sha256")
            if expected_parser_hash is not None:
                actual_parser_hash = sha256_file(args.parser_init)
                if actual_parser_hash != expected_parser_hash:
                    raise RuntimeError("HST parser initialization hash mismatch")
        parser_state = torch.load(args.parser_init, map_location="cpu", weights_only=True)
        model.parser.load_state_dict(parser_state, strict=True)
    elif args.parser_init:
        raise RuntimeError("a non-indexer parser must not load an HST parser initialization")
    if not args.smoke_only:
        expected_parameters = (
            strict_expected_value(authorization, "exact_unique_parameters")
            if strict_authorization_enabled(authorization)
            else authorization.get("exact_unique_parameters")
        )
        if expected_parameters != model.unique_parameter_count():
            raise RuntimeError("launch authorization parameter count mismatch")
    dtype = torch.bfloat16 if args.bf16 else torch.float32
    model = model.to(device=device, dtype=dtype)
    groups = component_parameter_groups(model, args.learning_rate, args.weight_decay)
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)
    raw_model = model
    if world_size > 1:
        model = DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        atomic_json(output_dir / "resolved_model_config.json", cfg.to_dict())
        atomic_json(output_dir / "run_args.json", vars(args))
        print(json.dumps({"event": "model_ready", "parameters": raw_model.unique_parameter_count()}), flush=True)

    parser_generator = torch.Generator(device=device).manual_seed(args.parser_seed + rank)
    tokens_per_step = args.batch_size * cfg.max_seq_len * args.grad_accum_steps * world_size
    max_steps = args.max_steps or math.ceil(args.max_tokens / tokens_per_step)
    milestone_steps = {
        int(value) for value in args.milestone_steps.split(",") if value.strip()
    }
    if any(step < 1 or step > max_steps for step in milestone_steps):
        raise RuntimeError("checkpoint milestone is outside the frozen training plan")
    start_step = 0
    tokens_seen = 0
    checkpoint = Path(args.resume) if args.resume else latest_checkpoint(output_dir) if args.auto_resume else None
    if checkpoint is not None:
        start_step, tokens_seen = load_checkpoint(
            checkpoint, raw_model, optimizer, rank, parser_generator
        )
    per_rank_token_quantum = cfg.max_seq_len * world_size
    if tokens_seen % per_rank_token_quantum:
        raise RuntimeError("checkpoint tokens_seen is not aligned to deterministic packed blocks")
    skip_blocks = tokens_seen // per_rank_token_quantum
    if args.data_order_manifest:
        dataset = VerifiedRollingPackedFineWeb(
            tokenizer,
            args.data_order_manifest,
            expected_canonical_sha256=args.data_order_canonical_sha256,
            base_url=args.rolling_base_url,
            cache_dir=args.rolling_cache_dir,
            event_log=output_dir / "data_order_events.jsonl",
            prefetched_only=args.rolling_prefetched_only,
            prefetch_wait_seconds=args.rolling_wait_seconds,
            seq_len=cfg.max_seq_len,
            batch_texts=64,
            rank=rank,
            world_size=world_size,
            shard_start=args.shard_start,
            num_shards=args.num_shards,
            skip_blocks=skip_blocks,
        )
    else:
        dataset = DeterministicPackedFineWeb(
            tokenizer,
            args.data_dir,
            seq_len=cfg.max_seq_len,
            file_glob=args.data_glob,
            batch_texts=64,
            rank=rank,
            world_size=world_size,
            shard_start=args.shard_start,
            num_shards=args.num_shards,
            skip_blocks=skip_blocks,
        )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=0,
        collate_fn=collate_packed,
        pin_memory=True,
        drop_last=True,
    )
    iterator = iter(loader)
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    stop_requested = False

    def request_stop(_signum, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)

    for step in range(start_step, max_steps):
        aggregate: dict[str, float] = {
            "ce": 0.0,
            "aux": 0.0,
            "total": 0.0,
            "g": 0.0,
            "f": 0.0,
            "actual_f": 0.0,
            "hard_f": 0.0,
            "hard_f_cal": 0.0,
            "p_mean": 0.0,
            "p_std": 0.0,
            "p_min": 0.0,
            "p_max": 0.0,
            "concept_count": 0.0,
            "cross_rms": 0.0,
        }
        last_output = None
        for micro_step in range(args.grad_accum_steps):
            try:
                batch = next(iterator)
            except StopIteration as exc:
                raise RuntimeError("training stream exhausted before the frozen token endpoint") from exc
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            synchronize = micro_step == args.grad_accum_steps - 1
            no_sync = contextlib.nullcontext() if synchronize or world_size == 1 else model.no_sync()
            with no_sync:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=args.bf16):
                    output = model(
                        batch["input_ids"],
                        labels=batch["labels"],
                        attention_mask=batch["attention_mask"],
                        example_ids=batch["example_ids"],
                        deterministic_parser=False,
                        parser_generator=parser_generator,
                        loss_chunk_size=args.loss_chunk_size,
                    )
                    if output.loss is None:
                        raise RuntimeError("training forward returned no loss")
                    loss = output.loss / args.grad_accum_steps
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at step={step} micro_step={micro_step}")
                loss.backward()
            aggregate["ce"] += float(output.ce_loss.detach())
            aggregate["aux"] += float(output.auxiliary_loss.detach())
            aggregate["total"] += float(output.total_loss.detach())
            aggregate["g"] += float(output.segmentation.g_global.detach())
            aggregate["f"] += float(output.segmentation.f_global.detach())
            actual_f = output.segmentation.actual_f_global
            if actual_f is None:
                actual_f = global_mean(
                    output.segmentation.boundaries.to(output.segmentation.probabilities.dtype),
                    batch["attention_mask"],
                )
            aggregate["actual_f"] += float(actual_f.detach())
            aggregate["hard_f"] += float(output.deterministic_hard_f.detach())
            hard_f_cal = global_mean(
                (output.segmentation.probabilities.float() >= args.diagnostic_threshold).to(
                    output.segmentation.probabilities.dtype
                ),
                batch["attention_mask"],
            )
            aggregate["hard_f_cal"] += float(hard_f_cal.detach())
            nonforced = output.segmentation.probabilities[
                batch["attention_mask"] & ~output.segmentation.forced_starts
            ].detach().float()
            aggregate["p_mean"] += float(nonforced.mean())
            aggregate["p_std"] += float(nonforced.std(unbiased=False))
            aggregate["p_min"] += float(nonforced.min())
            aggregate["p_max"] += float(nonforced.max())
            aggregate["concept_count"] += float(output.concept_batch.valid_mask.sum(dim=1).float().mean())
            aggregate["cross_rms"] += float(output.cross_attention_rms.detach())
            last_output = output

        grad_token = module_gradient_norm(raw_model, ("encoder.", "decoder."))
        grad_concept = module_gradient_norm(raw_model, ("concept_transformer.", "smoother."))
        grad_parser = module_gradient_norm(raw_model, ("parser.",))
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.max_grad_norm)
        learning_rate = cosine_learning_rate(step, max_steps, args.warmup_steps, args.learning_rate, args.min_learning_rate)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        tokens_seen = min(tokens_seen + tokens_per_step, args.max_tokens)

        if (
            (step + 1) % args.log_interval == 0
            or tokens_seen >= args.max_tokens
        ) and rank == 0:
            elapsed = max(time.perf_counter() - started, 1e-6)
            divisor = float(args.grad_accum_steps)
            metrics = {
                "event": "train",
                "step": step + 1,
                "tokens_seen": tokens_seen,
                "ce_loss": aggregate["ce"] / divisor,
                "aux_loss": aggregate["aux"] / divisor,
                "total_loss": aggregate["total"] / divisor,
                "g_global": aggregate["g"] / divisor,
                "sampled_f_global": aggregate["f"] / divisor,
                "actual_boundary_f_global": aggregate["actual_f"] / divisor,
                "deterministic_hard_f": aggregate["hard_f"] / divisor,
                "hard_f_at_dlcm_theta_D": aggregate["hard_f_cal"] / divisor,
                "hard_r_at_0.5": 1.0 / max(aggregate["hard_f"] / divisor, 1e-12),
                "hard_r_at_dlcm_theta_D": 1.0 / max(aggregate["hard_f_cal"] / divisor, 1e-12),
                "parser_p_mean": aggregate["p_mean"] / divisor,
                "parser_p_std": aggregate["p_std"] / divisor,
                "parser_p_min_mean_over_microbatches": aggregate["p_min"] / divisor,
                "parser_p_max_mean_over_microbatches": aggregate["p_max"] / divisor,
                "sampled_tokens_per_concept": 1.0 / max(aggregate["f"] / divisor, 1e-12),
                "actual_tokens_per_concept": 1.0 / max(aggregate["actual_f"] / divisor, 1e-12),
                "concept_count_mean": aggregate["concept_count"] / divisor,
                "cross_attention_rms": aggregate["cross_rms"] / divisor,
                "grad_norm_token": grad_token,
                "grad_norm_concept": grad_concept,
                "grad_norm_parser": grad_parser,
                "learning_rate": learning_rate,
                "throughput_tokens_per_second": tokens_seen / elapsed,
                "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device),
            }
            if cfg.parser_type == "fixed_r4_shadow_indexer":
                metrics.update(
                    {
                        "shadow_indexer_sampled_f_global": aggregate["f"] / divisor,
                        "shadow_indexer_sampled_tokens_per_concept": 1.0
                        / max(aggregate["f"] / divisor, 1e-12),
                        "shadow_indexer_hard_f_at_0.5": aggregate["hard_f"] / divisor,
                        "fixed_realized_f": aggregate["actual_f"] / divisor,
                        "fixed_realized_R": 1.0 / max(aggregate["actual_f"] / divisor, 1e-12),
                    }
                )
            if last_output is not None:
                metrics.update(
                    concept_length_statistics(last_output.concept_batch.lengths, last_output.concept_batch.valid_mask)
                )
                counts = last_output.concept_batch.valid_mask.sum(dim=1).float()
                metrics["concept_count_std"] = float(counts.std(unbiased=False))
                metrics["all_masked_cross_attention_fraction"] = float(
                    (~last_output.rows_with_visible_concept & batch["attention_mask"]).float().mean()
                )
                completed_positions = (
                    last_output.concept_batch.token_to_concept > 0
                ) & batch["attention_mask"]
                metrics["unexpected_all_masked_completed_fraction"] = float(
                    (~last_output.rows_with_visible_concept & completed_positions).float().mean()
                )
            line = json.dumps(metrics, sort_keys=True)
            print(line, flush=True)
            with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")

        if (
            (step + 1) % args.save_interval == 0
            or (step + 1) in milestone_steps
            or tokens_seen >= args.max_tokens
        ):
            save_checkpoint(
                output_dir,
                raw_model,
                optimizer,
                step=step + 1,
                tokens_seen=tokens_seen,
                rank=rank,
                parser_generator=parser_generator,
            )
            if rank == 0 and args.keep_last_checkpoints:
                removed = prune_owned_checkpoints(
                    output_dir,
                    keep_last=args.keep_last_checkpoints,
                    milestone_steps=milestone_steps,
                )
                if removed:
                    print(json.dumps({"event": "checkpoint_retention", "removed": removed}), flush=True)
            if dist.is_initialized():
                dist.barrier()
        if tokens_seen >= args.max_tokens:
            break
        if stop_requested:
            save_checkpoint(
                output_dir,
                raw_model,
                optimizer,
                step=step + 1,
                tokens_seen=tokens_seen,
                rank=rank,
                parser_generator=parser_generator,
            )
            if rank == 0 and args.keep_last_checkpoints:
                removed = prune_owned_checkpoints(
                    output_dir,
                    keep_last=args.keep_last_checkpoints,
                    milestone_steps=milestone_steps,
                )
                if removed:
                    print(json.dumps({"event": "checkpoint_retention", "removed": removed}), flush=True)
            if dist.is_initialized():
                dist.barrier()
            if rank == 0:
                print(json.dumps({"event": "signal_checkpoint", "step": step + 1}), flush=True)
            break

    # Hugging Face streaming datasets retain native pyarrow iterator state.  Letting
    # that state survive until interpreter shutdown can race CUDA/native-extension
    # teardown and abort in cyclic GC after an otherwise successful run.  Release
    # the input pipeline while all runtimes are still alive, then collect it under
    # our control before tearing down distributed/CUDA state.
    del iterator
    del loader
    del dataset
    gc.collect()
    torch.cuda.synchronize(device)

    if rank == 0:
        print(json.dumps({"event": "input_pipeline_closed"}), flush=True)

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
