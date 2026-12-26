# HST

PyTorch source for studying how a hierarchical language model groups token states into concepts. The model encodes tokens, pools adjacent states between segment starts, processes the concepts, and lets the decoder attend to completed concepts.

## Quick start

Use Python 3.10+ with a recent PyTorch build. In a fresh environment, run the following from the repository root.

```sh
python -m pip install -e ".[test]"
python -m pytest -q
```

The CPU tests use synthetic inputs. They exercise the three scorer architectures, teacher targets, boundary replacements, local relocation, and the optional score-function gradient. No datasets, accelerator or model downloads are needed for the tests.

For a small forward pass with the matched-logit model:

```python
import torch
from matched_logit.config import tiny_architecture
from matched_logit.model import HST

torch.manual_seed(7)
cfg = tiny_architecture()
model = HST(cfg).eval()
tokens = torch.arange(cfg.max_seq_len).unsqueeze(0)
with torch.no_grad():
    out = model(tokens, generator=torch.Generator().manual_seed(3))
print(out.actions, out.ce.item())
```

This example uses random weights. The matched-logit model samples boundaries even in evaluation mode unless supplied with an explicit action mask.

## Source map

| Path | Purpose |
| --- | --- |
| `dlcm_hst/` | Token and concept layers, hard segmentation, pooling, calibration, data packing, training utilities and chunked evaluation |
| `model_factory.py`, `indexer.py` | Three scorer variants sharing a backbone initialization. A uses projected cosine, B uses an adjacent-state MLP and C uses a local causal Transformer. |
| `teacher.py`, `stage1.py` | First-block teacher targets and paired B/C scorer distillation |
| `train_dlcm.py` | Base language-model training loop and input checks |
| `interventions/` | Native, Bernoulli and fixed-stride grouping, explicit boundary masks and target-window scoring |
| `matched_logit/` | Separate MLP implementation with an optional REINFORCE term. `Trainer(model, rf_enabled=False)` disables this term while retaining the rate objective. |

In the intervention code, a true mask entry marks the **start** of a segment. Position zero and document starts are mandatory. See `interventions/test_boundaries.py` for an example that swaps adjacent segment lengths and compares the same later targets.

## Scope

This is an initial source release. The public modules omit cluster-specific launch wrappers and use local tokenizer files. The training utilities retain input and initialization checks. The base trainer uses CUDA and expects a configuration, data and a run manifest for full training. Install the `train` extra for the tokenizer and dataset adapters, then see `python train_dlcm.py --help`. The separate Stage 1 routine expects aligned teacher targets. The base trainer alone does not orchestrate all three variants.

Use dedicated output and rolling-cache directories. The trainer can prune checkpoints and discard consumed cached shards. Only resume from trusted local checkpoints.

The repository contains no datasets, weights, evaluation outputs or paper files. Reproducing a specific run also requires its data ordering, tokenizer, initial states and evaluation settings.

## License

The code is released under the [MIT License](LICENSE). External models, datasets and dependencies have their own terms.
