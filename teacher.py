"""New Block1 causal target, not historical embedding-derived supervision."""

import torch
import torch.nn.functional as F


def triple_mask(valid, examples, sample_ids=None):
    mask = torch.zeros_like(valid, dtype=torch.bool)
    if valid.shape[1] < 3:
        return mask
    triple = valid[:, 2:] & valid[:, 1:-1] & valid[:, :-2]
    triple &= (examples[:, 2:] == examples[:, 1:-1]) & (examples[:, 1:-1] == examples[:, :-2])
    if sample_ids is not None:
        triple &= (sample_ids[:, 2:] == sample_ids[:, 1:-1]) & (
            sample_ids[:, 1:-1] == sample_ids[:, :-2]
        )
    mask[:, 2:] = triple
    return mask


def block1_targets(hidden, valid, examples, sample_ids=None):

    if hidden.ndim != 3 or hidden.shape[:2] != valid.shape or examples.shape != valid.shape:
        raise ValueError("Teacher shapes do not match")
    valid = valid.bool()
    mask = triple_mask(valid, examples, sample_ids)
    h = hidden.detach().float()
    if not torch.isfinite(h[valid]).all():
        raise FloatingPointError("Nonfinite teacher state")
    norm = torch.linalg.vector_norm(h, dim=-1)
    needed = mask.clone()
    if valid.shape[1] >= 3:
        needed[:, 1:-1] |= mask[:, 2:]
        needed[:, :-2] |= mask[:, 2:]
    if torch.any(needed & (norm <= 0)):
        raise FloatingPointError("Undefined zero-norm cosine")
    z = h / norm.clamp_min(1e-12).unsqueeze(-1)
    sim = (z[:, :-1] * z[:, 1:]).sum(-1)
    target = torch.zeros_like(valid, dtype=torch.float32)
    if valid.shape[1] >= 3:
        target[:, 2:] = (sim[:, 1:] - sim[:, :-1]).abs() / 2
    if not torch.isfinite(target[mask]).all():
        raise FloatingPointError("Nonfinite target")
    overshoot = float((target[mask] - 1).clamp_min(0).max()) if mask.any() else 0.0
    if overshoot > 2e-6:
        raise FloatingPointError("Material teacher range violation")
    # Outside-mask zeros are storage placeholders, never supervised targets.
    return (
        target.masked_fill(~mask, 0),
        mask,
        {"range_overshoot_max": overshoot, "valid_targets": int(mask.sum()), "target_fp32": True},
    )


def distribution_kl(raw_probabilities, target, mask):

    if raw_probabilities.shape != target.shape or mask.shape != target.shape:
        raise ValueError("Loss shape mismatch")
    if not torch.isfinite(raw_probabilities[mask]).all() or not torch.isfinite(target[mask]).all():
        raise FloatingPointError("Nonfinite supervised score")
    if torch.any(raw_probabilities[mask] < 0) or torch.any(target[mask] < 0):
        raise ValueError("Negative distribution mass")
    student = raw_probabilities.float().masked_fill(~mask, 0)
    teacher = target.detach().float().masked_fill(~mask, 0)
    usable = mask.any(-1) & (teacher.sum(-1) > 0) & (student.sum(-1) > 0)
    if not usable.all():
        # Fail before paired schedule release rather than changing the update budget.
        raise ValueError(
            "Empty/zero-mass supervision row: reconcile identical B/C data before training"
        )
    student = student / student.sum(-1, keepdim=True).clamp_min(1e-12)
    teacher = teacher / teacher.sum(-1, keepdim=True).clamp_min(1e-12)
    return F.kl_div(student.clamp_min(1e-12).log(), teacher, reduction="batchmean")


class _BlockCaptured(Exception):
    pass


class FirstBlockTeacher:
    """Resolve and observe an actual Qwen3 module; runtime identity audit required."""

    def __init__(self, model):

        if getattr(model.config, "model_type", None) != "qwen3":
            raise ValueError("Not the frozen Qwen3 teacher")
        self.model = model.eval()
        self.model.requires_grad_(False)
        self.module_path = "layers.0"
        self.block = model.get_submodule(self.module_path)
        if type(self.block).__name__ != "Qwen3DecoderLayer":
            raise ValueError("Unverified first-block implementation")
        self.verified = False

    @staticmethod
    def tensor(output):
        return output[0] if isinstance(output, (tuple, list)) else output

    @torch.no_grad()
    def audit(self, input_ids, attention_mask):
        captured = []
        embedded = []
        h = self.block.register_forward_hook(
            lambda module, args, output: captured.append(self.tensor(output).detach().clone())
        )
        e = self.model.get_submodule("embed_tokens").register_forward_hook(
            lambda module, args, output: embedded.append(output.detach().clone())
        )
        try:
            output = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
        finally:
            h.remove()
            e.remove()
        if len(captured) != 1 or len(embedded) != 1:
            raise RuntimeError("Hook invocation mismatch")
        first = captured[0]
        if first.shape[:2] != input_ids.shape:
            raise RuntimeError("Block output shape mismatch")
        matches = [
            i
            for i, v in enumerate(output.hidden_states)
            if v.shape == first.shape and torch.equal(v, first)
        ]
        if not matches or not torch.equal(output.hidden_states[0], embedded[0]):
            raise RuntimeError("Unverified hidden-state semantics")
        if torch.equal(first, embedded[0]):
            raise RuntimeError("Block output indistinguishable from embedding; investigate")
        self.verified = True
        return {
            "module_path": self.module_path,
            "module_class": type(self.block).__name__,
            "shape": list(first.shape),
            "dtype": str(first.dtype),
            "matching_hidden_state_indices": matches,
            "hidden_states_0_is_embedding": True,
            "first_block_differs_from_embedding": True,
        }

    @torch.no_grad()
    def extract_region(self, input_ids, attention_mask):

        if not self.verified:
            raise RuntimeError("First-block hook audit must precede teacher extraction")
        if not attention_mask.bool().all():
            raise ValueError("Pass one contiguous valid region; split padding gaps upstream")
        captured = []

        def capture(module, args, output):
            captured.append(self.tensor(output).detach().clone())
            raise _BlockCaptured()

        handle = self.block.register_forward_hook(capture)
        try:
            try:
                self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    return_dict=True,
                )
            except _BlockCaptured:
                pass
        finally:
            handle.remove()
        if len(captured) != 1:
            raise RuntimeError("Teacher did not execute exactly one first block")
        return captured[0]
