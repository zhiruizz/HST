"""Explicit optimizer participation history, independent of moment presence."""
import math
import torch


def ordered_parameters(model, optimizer):
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    result = []
    seen = set()
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            name = names.get(id(parameter))
            if name is None or name in seen:
                raise ValueError("UNKNOWN_OR_DUPLICATE_OPTIMIZER_PARAMETER")
            result.append((name, parameter))
            seen.add(name)
    return result


def validate_history(history, names, *, global_step):
    fields = {"schema", "update_counts", "ever_participated", "initialized", "last_participated"}
    if not isinstance(history, dict) or set(history) != fields or history["schema"] != "exp09-participation/v1":
        raise ValueError("PARTICIPATION_HISTORY_REQUIRED")
    counts = history["update_counts"]
    if not isinstance(counts, dict) or set(counts) != set(names):
        raise ValueError("PARTICIPATION_PARAMETER_SET_CHANGED")
    if any(type(counts[name]) is not int or not 0 <= counts[name] <= global_step for name in names):
        raise ValueError("INVALID_PARAMETER_UPDATE_COUNT")
    expected = [name for name in names if counts[name] > 0]
    if history["ever_participated"] != expected or history["initialized"] != expected:
        raise ValueError("INITIALIZED_PARTICIPATION_SET_MISMATCH")
    last = history["last_participated"]
    if not isinstance(last, list) or last != [name for name in names if name in last] or set(last) - set(expected):
        raise ValueError("INVALID_LAST_PARTICIPATION_MASK")
    if global_step == 0 and last:
        raise ValueError("PARTICIPATION_BEFORE_FIRST_UPDATE")
    return counts


def validate_state_map(states, parameters, counts, *, check_values):
    """Missing mature state is an error; never-participating parameters stay absent."""
    expected = {key for key in parameters if counts[key] > 0}
    if set(states) != expected:
        raise ValueError("MISSING_OR_UNEXPECTED_OPTIMIZER_STATE")
    for key in expected:
        state, parameter = states[key], parameters[key]
        if not isinstance(state, dict) or set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("INCOMPLETE_OPTIMIZER_STATE")
        step = state["step"]
        if isinstance(step, torch.Tensor) and step.numel() != 1:
            raise ValueError("INVALID_PARAMETER_OPTIMIZER_STEP")
        numeric_step = float(step)
        if not math.isfinite(numeric_step) or numeric_step != counts[key]:
            raise ValueError("PARAMETER_UPDATE_COUNT_MISMATCH")
        for field in ("exp_avg", "exp_avg_sq"):
            moment = state[field]
            if (not isinstance(moment, torch.Tensor) or moment.shape != parameter.shape or
                    moment.dtype != parameter.dtype or moment.layout != torch.strided):
                raise ValueError("INVALID_MOMENT_SCHEMA")
            if check_values and (not bool(torch.isfinite(moment).all()) or
                                 (field == "exp_avg_sq" and bool((moment < 0).any()))):
                raise ValueError("INVALID_MOMENT_VALUES")
