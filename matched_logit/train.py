"""Eight-microbatch trainer with explicit precision and commit boundaries."""
import math
import torch
from .participation import ordered_parameters, validate_history, validate_state_map


def parameter_groups(model, lr=3e-4):
    buckets = {"token": [], "concept": [], "other_embedding": []}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith(("encoder.", "decoder.", "final_norm.")):
            key = "token"
        elif name.startswith(("concept_transformer.", "concept_norm.", "smoother.")):
            key = "concept"
        else:
            key = "other_embedding"
        buckets[key].append(parameter)
    return [dict(params=p, component_group=k, lr=lr, weight_decay=.1)
            for k, p in buckets.items() if p]


def learning_rate(step):
    if type(step) is not int or step < 0 or step >= 122070:
        raise ValueError("STEP_OUTSIDE_FROZEN_HORIZON")
    if step < 500:
        return .0003 * (step + 1) / 500
    progress = (step - 500) / (122070 - 500)
    return .00003 + .5 * (.0003 - .00003) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def clip_global(parameters, limit=1.):
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("INVALID_CLIP_LIMIT")
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not gradients:
        return 0., 1.
    norm = torch.stack([g.double().square().sum() for g in gradients]).sum().sqrt()
    if not bool(torch.isfinite(norm)):
        raise FloatingPointError("NONFINITE_GROUP_GRADIENT")
    coefficient = (limit / (norm + 1e-6)).clamp(max=1.)
    for g in gradients:
        g.mul_(coefficient.to(g.dtype))
    return float(norm), float(coefficient)


class Trainer:
    def __init__(self, model, *, parser_seed=20260818, mixed=False, rf_enabled=True):
        if any(p.dtype not in (torch.float32, torch.float64) for p in model.parameters()):
            raise ValueError("FP32_OR_FP64_MASTER_PARAMETERS_REQUIRED")
        if type(rf_enabled) is not bool:
            raise TypeError("EXPLICIT_BOOLEAN_RF_SWITCH_REQUIRED")
        self.rf_enabled = rf_enabled
        self.model = model
        self.optimizer = torch.optim.AdamW(parameter_groups(model), betas=(.9, .95), eps=1e-8,
                                           foreach=False, fused=False)
        self.generator = torch.Generator(device=next(model.parameters()).device).manual_seed(parser_seed)
        self.mixed = mixed
        self.step, self.tokens_seen, self.data_cursor = 0, 0, 0
        self.baseline = 0.
        self._ce = []
        self._tokens = 0
        self._frozen = None
        self.failed = False
        if any(p.grad is not None for p in model.parameters()):
            raise ValueError("TRAINER_CONSTRUCTION_REQUIRES_NO_GRADIENTS")
        self.update_counts = {name: 0 for name, _ in ordered_parameters(model, self.optimizer)}
        self.last_participated = []

    def boundary(self):
        if (self.failed or self._ce or self._frozen is not None or self._tokens != 0 or
                any(p.grad is not None for p in self.model.parameters())):
            raise RuntimeError("ONLY_CLEAN_OPTIMIZER_BOUNDARY_ALLOWED")
        self.validate_optimizer_history(check_values=False)

    def participation_history(self):
        names = [name for name, _ in ordered_parameters(self.model, self.optimizer)]
        positive = [name for name in names if self.update_counts[name] > 0]
        return {"schema": "exp09-participation/v1", "update_counts": dict(self.update_counts),
                "ever_participated": positive, "initialized": positive,
                "last_participated": list(self.last_participated)}

    def validate_optimizer_history(self, *, check_values):
        ordered = ordered_parameters(self.model, self.optimizer)
        parameters = dict(ordered)
        counts = validate_history(self.participation_history(), list(parameters), global_step=self.step)
        states = {name: self.optimizer.state[p] for name, p in ordered if p in self.optimizer.state}
        validate_state_map(states, parameters, counts, check_values=check_values)

    def microbatch(self, input_ids, *, valid=None, examples=None, actions=None):
        if self.failed or len(self._ce) >= 8 or self.step >= 122070:
            raise RuntimeError("FAILED_OR_FULL_GROUP")
        if input_ids.shape != (1, self.model.cfg.max_seq_len):
            raise ValueError("FROZEN_FULL_LENGTH_MICROBATCH_REQUIRED")
        if valid is not None and not bool(valid.all()):
            raise ValueError("TRAINING_STREAM_MUST_BE_FULLY_PACKED")
        if not self._ce:
            self.boundary()
            self._frozen = self.baseline
        device = next(self.model.parameters()).device
        try:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=self.mixed):
                output = self.model(input_ids, valid=valid, examples=examples, generator=self.generator,
                                    actions=actions, activation_dtype=torch.bfloat16 if self.mixed else None)
                ce = output.ce.detach().double()
                advantage = ce - ce.new_tensor(self._frozen)
                rf = advantage * output.logp
                if self.rf_enabled:
                    loss = (output.ce + .01 * output.rate + rf) / 8
                else:
                    loss = (output.ce + .01 * output.rate) / 8
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("NONFINITE_MICROBATCH_OBJECTIVE")
            loss.backward()
            self._ce.append(float(ce))
            self._tokens += input_ids.numel()
            return output, {"ce": float(ce), "advantage": float(advantage),
                            "baseline": self._frozen, "logp": float(output.logp.detach()),
                            "loss": float(loss.detach()), "microbatch": len(self._ce)}
        except BaseException:
            self.failed = True
            raise

    def commit(self):
        if self.failed or len(self._ce) != 8 or self._tokens != 8 * self.model.cfg.max_seq_len:
            raise RuntimeError("COMMIT_REQUIRES_EXACTLY_EIGHT_MICROBATCHES")
        try:
            self.validate_optimizer_history(check_values=False)
            participating = [name for name, p in ordered_parameters(self.model, self.optimizer) if p.grad is not None]
            norm, factor = clip_global(self.model.parameters())
            lr = learning_rate(self.step)
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            self.optimizer.step()
            if any(not bool(torch.isfinite(p).all()) for p in self.model.parameters()):
                raise FloatingPointError("NONFINITE_POST_ADAMW_PARAMETER")
            for name in participating:
                self.update_counts[name] += 1
            self.last_participated = participating
            # Same sequential binary64 EMA update order as the reference.
            mean_ce = sum(self._ce) / 8
            self.baseline = .99 * self.baseline + .01 * mean_ce
            self.step += 1
            self.tokens_seen += self._tokens
            self.data_cursor += 8
            self._ce, self._tokens, self._frozen = [], 0, None
            self.optimizer.zero_grad(set_to_none=True)
            self.validate_optimizer_history(check_values=False)
            return {"step": self.step, "tokens_seen": self.tokens_seen,
                    "baseline_next": self.baseline, "global_norm_preclip": norm,
                    "clip_coefficient": factor, "lr": lr}
        except BaseException:
            self.failed = True
            raise
