from __future__ import annotations

import glob
import hashlib
import json
import logging
import os
import time
import urllib.parse
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import IterableDataset


LOGGER = logging.getLogger(__name__)


def canonical_json_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DeterministicPackedFineWeb(IterableDataset):
    """Deterministic local-parquet stream with document identity retained.

    The token stream matches the legacy project convention: document tokens are
    concatenated with EOS and sliced into fixed-length blocks. The additional
    example_ids tensor changes no token or label; it exists solely to force a
    parser boundary and prevent cross-document pooling.

    Distributed assignment is declared at document granularity. Rank r receives
    documents whose global row index is congruent to r modulo world_size, then
    packs its local stream deterministically. DLCM and HST must use the same
    world_size and rank layout to replay byte-identical per-rank batches.
    """

    def __init__(
        self,
        tokenizer,
        data_dir: str,
        *,
        seq_len: int,
        file_glob: str = "*.parquet",
        text_field: str = "text",
        batch_texts: int = 64,
        rank: int = 0,
        world_size: int = 1,
        shard_start: int = 0,
        num_shards: int = 0,
        skip_blocks: int = 0,
    ) -> None:
        super().__init__()
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("invalid distributed rank/world_size")
        self.tokenizer = tokenizer
        self.data_dir = data_dir
        self.seq_len = seq_len
        self.file_glob = file_glob
        self.text_field = text_field
        self.batch_texts = batch_texts
        self.rank = rank
        self.world_size = world_size
        self.shard_start = shard_start
        self.num_shards = num_shards
        if skip_blocks < 0:
            raise ValueError("skip_blocks must be non-negative")
        self.skip_blocks = skip_blocks

    def files(self) -> list[str]:
        pattern = self.file_glob if os.path.isabs(self.file_glob) else os.path.join(self.data_dir, self.file_glob)
        files = sorted(glob.glob(pattern))[max(self.shard_start, 0) :]
        if self.num_shards > 0:
            files = files[: self.num_shards]
        if not files:
            raise FileNotFoundError(f"no parquet shards matched {pattern}")
        return files

    def _rows(self):
        from datasets import load_dataset

        files = self.files()
        LOGGER.info("rank=%d local parquet shards=%d first=%s last=%s", self.rank, len(files), files[0], files[-1])
        return load_dataset("parquet", data_files=files, split="train", streaming=True)

    def _emit(
        self,
        token_lists: list[list[int]],
        document_ids: list[int],
        token_buffer: list[int],
        example_buffer: list[int],
    ) -> Iterator[dict[str, Tensor]]:
        for tokens, document_id in zip(token_lists, document_ids, strict=True):
            if not tokens:
                continue
            document_tokens = tokens + [self.tokenizer.eos_token_id]
            token_buffer.extend(document_tokens)
            example_buffer.extend([document_id] * len(document_tokens))
            while len(token_buffer) >= self.seq_len:
                block = token_buffer[: self.seq_len]
                examples = example_buffer[: self.seq_len]
                del token_buffer[: self.seq_len]
                del example_buffer[: self.seq_len]
                ids = torch.tensor(block, dtype=torch.long)
                yield {
                    "input_ids": ids,
                    "labels": ids.clone(),
                    "attention_mask": torch.ones(self.seq_len, dtype=torch.bool),
                    "example_ids": torch.tensor(examples, dtype=torch.long),
                }

    def __iter__(self) -> Iterator[dict[str, Tensor]]:
        # num_workers=0 is mandatory in the formal plan; worker-level sharding is
        # deliberately unsupported because it changes pack boundaries.
        worker = torch.utils.data.get_worker_info()
        if worker is not None:
            raise RuntimeError("DeterministicPackedFineWeb requires DataLoader(num_workers=0)")
        token_buffer: list[int] = []
        example_buffer: list[int] = []
        texts: list[str] = []
        document_ids: list[int] = []
        blocks_to_skip = self.skip_blocks

        def emit_or_skip(encoded, encoded_document_ids):
            nonlocal blocks_to_skip
            for block in self._emit(encoded, encoded_document_ids, token_buffer, example_buffer):
                if blocks_to_skip:
                    blocks_to_skip -= 1
                    continue
                yield block

        for global_document_id, row in enumerate(self._rows()):
            if global_document_id % self.world_size != self.rank:
                continue
            text = row.get(self.text_field, "")
            if not text:
                continue
            texts.append(text)
            document_ids.append(global_document_id)
            if len(texts) >= self.batch_texts:
                encoded = self.tokenizer(
                    texts,
                    add_special_tokens=False,
                    truncation=False,
                    padding=False,
                    return_attention_mask=False,
                    return_token_type_ids=False,
                )["input_ids"]
                yield from emit_or_skip(encoded, document_ids)
                texts.clear()
                document_ids.clear()
        if texts:
            encoded = self.tokenizer(
                texts,
                add_special_tokens=False,
                truncation=False,
                padding=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            )["input_ids"]
            yield from emit_or_skip(encoded, document_ids)


class VerifiedRollingPackedFineWeb(DeterministicPackedFineWeb):
    """Exact HST data order with one hash-verified public shard cached at a time."""

    def __init__(
        self,
        tokenizer,
        data_order_manifest: str | Path,
        *,
        expected_canonical_sha256: str,
        base_url: str,
        cache_dir: str | Path,
        event_log: str | Path,
        seq_len: int,
        prefetched_only: bool = False,
        prefetch_wait_seconds: int = 0,
        text_field: str = "text",
        batch_texts: int = 64,
        rank: int = 0,
        world_size: int = 1,
        shard_start: int = 0,
        num_shards: int = 0,
        skip_blocks: int = 0,
    ) -> None:
        super().__init__(
            tokenizer,
            data_dir="",
            seq_len=seq_len,
            file_glob="*.parquet",
            text_field=text_field,
            batch_texts=batch_texts,
            rank=rank,
            world_size=world_size,
            shard_start=shard_start,
            num_shards=num_shards,
            skip_blocks=skip_blocks,
        )
        manifest_path = Path(data_order_manifest)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual = canonical_json_sha256(manifest)
        if actual != expected_canonical_sha256:
            raise RuntimeError(
                f"data-order canonical hash mismatch: {actual} != {expected_canonical_sha256}"
            )
        if manifest.get("schema") != "dlcm-hst-data-order-v1":
            raise RuntimeError("unexpected data-order manifest schema")
        ordering = manifest.get("ordering", {})
        required = {
            "sequence_length": seq_len,
            "shuffle": False,
            "dataloader_workers": 0,
            "tokenizer_add_special_tokens": False,
            "append_eos_per_nonempty_document": True,
            "packing": "concatenate then left-to-right fixed blocks",
        }
        for key, expected in required.items():
            if ordering.get(key) != expected:
                raise RuntimeError(f"data-order field mismatch for {key}")
        records = list(manifest.get("training_shards", []))
        relative_paths = [str(record.get("relative_path", "")) for record in records]
        if relative_paths != sorted(relative_paths) or len(relative_paths) != len(set(relative_paths)):
            raise RuntimeError("training shard order is not unique lexicographic order")
        for record in records:
            relative = str(record.get("relative_path", ""))
            if not relative.endswith(".parquet") or Path(relative).name != relative:
                raise RuntimeError(f"unsafe rolling shard path: {relative!r}")
            if len(str(record.get("sha256", ""))) != 64 or int(record.get("size_bytes", 0)) <= 0:
                raise RuntimeError(f"invalid rolling shard authority: {relative}")
        selected = records[max(shard_start, 0) :]
        if num_shards > 0:
            selected = selected[:num_shards]
        if not selected:
            raise RuntimeError("rolling data-order selection is empty")
        self.records = selected
        self.base_url = base_url.rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.event_log = Path(event_log)
        self.prefetched_only = bool(prefetched_only)
        self.prefetch_wait_seconds = int(prefetch_wait_seconds)
        if self.prefetched_only and self.prefetch_wait_seconds <= 0:
            raise RuntimeError("prefetched-only rolling data requires a positive wait timeout")
        self.data_order_manifest = manifest_path
        self.data_order_canonical_sha256 = actual

    def _event(self, value: dict[str, object]) -> None:
        value = {"schema": "fixed-r4-rolling-data-event-v1", **value}
        line = json.dumps(value, sort_keys=True)
        print(line, flush=True)
        self.event_log.parent.mkdir(parents=True, exist_ok=True)
        with self.event_log.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def _download(self, record: dict[str, object]) -> Path:
        relative = str(record["relative_path"])
        expected_sha = str(record["sha256"])
        expected_bytes = int(record["size_bytes"])
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        target = self.cache_dir / relative
        ready = target.with_suffix(target.suffix + ".ready.json")
        if self.prefetched_only:
            if not target.exists() or not ready.exists():
                deadline = time.monotonic() + self.prefetch_wait_seconds
                self._event(
                    {
                        "event": "prefetch_wait_start",
                        "relative_path": relative,
                        "timeout_seconds": self.prefetch_wait_seconds,
                    }
                )
                while not target.exists() or not ready.exists():
                    failure = self.cache_dir / "PREFETCH_FAILED.json"
                    if failure.exists():
                        raise RuntimeError(
                            f"login-node prefetch failed: {failure.read_text(encoding='utf-8')}"
                        )
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"timed out waiting for prefetched shard: {relative}")
                    time.sleep(5)
            receipt = json.loads(ready.read_text(encoding="utf-8"))
            if (
                receipt.get("status") != "READY"
                or receipt.get("relative_path") != relative
                or receipt.get("sha256") != expected_sha
                or int(receipt.get("bytes", -1)) != expected_bytes
            ):
                raise RuntimeError(f"invalid prefetch ready receipt: {ready}")
        if target.exists():
            actual_sha = sha256_file(target)
            if target.stat().st_size != expected_bytes or actual_sha != expected_sha:
                raise RuntimeError(f"existing rolling shard is invalid: {target}")
            self._event(
                {
                    "event": "reuse_verified_shard",
                    "relative_path": relative,
                    "bytes": expected_bytes,
                    "sha256": expected_sha,
                }
            )
            return target

        if self.prefetched_only:
            raise RuntimeError(f"prefetched shard disappeared before validation: {relative}")

        temporary = target.with_name(f".{target.name}.{os.getpid()}.partial")
        if temporary.exists():
            raise RuntimeError(f"refusing stale rolling partial: {temporary}")
        quoted = urllib.parse.quote(relative)
        url = f"{self.base_url}/{quoted}?download=true"
        self._event({"event": "download_start", "relative_path": relative, "url": url})
        digest = hashlib.sha256()
        size = 0
        request = urllib.request.Request(url, headers={"User-Agent": "hst-fixed-r4-control/1"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response, temporary.open("xb") as output:
                while chunk := response.read(8 << 20):
                    output.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            actual_sha = digest.hexdigest()
            if size != expected_bytes or actual_sha != expected_sha:
                raise RuntimeError(
                    f"downloaded rolling shard mismatch for {relative}: "
                    f"bytes={size}/{expected_bytes} sha={actual_sha}/{expected_sha}"
                )
            os.replace(temporary, target)
        except BaseException:
            if temporary.exists():
                temporary.unlink()
            raise
        self._event(
            {
                "event": "download_complete",
                "relative_path": relative,
                "bytes": size,
                "sha256": actual_sha,
            }
        )
        return target

    def _rows(self):
        from datasets import load_dataset

        try:
            for record in self.records:
                local_path = self._download(record)
                completed = False
                ready = local_path.with_suffix(local_path.suffix + ".ready.json")
                try:
                    rows = load_dataset(
                        "parquet",
                        data_files=[str(local_path)],
                        split="train",
                        streaming=True,
                    )
                    for row in rows:
                        yield row
                    completed = True
                finally:
                    self._event(
                        {
                            "event": "consume_complete" if completed else "consume_closed",
                            "relative_path": str(record["relative_path"]),
                        }
                    )
                    if local_path.exists():
                        local_path.unlink()
                    if ready.exists():
                        ready.unlink()
                    self._event(
                        {
                            "event": "rolling_cache_deleted",
                            "relative_path": str(record["relative_path"]),
                        }
                    )
        finally:
            if self.prefetched_only:
                sentinel = self.cache_dir / "CONSUMER_CLOSED.json"
                temporary = sentinel.with_suffix(".json.tmp")
                value = {
                    "schema": "fixed-r4-rolling-consumer-closed-v1",
                    "status": "CLOSED",
                }
                temporary.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")
                os.replace(temporary, sentinel)
                self._event({"event": "consumer_closed"})


def collate_packed(batch: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    keys = ("input_ids", "labels", "attention_mask", "example_ids")
    return {key: torch.stack([item[key] for item in batch]) for key in keys}
