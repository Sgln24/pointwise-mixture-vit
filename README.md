# Per-Layer Learnable Mixture of Point-Wise Normalizations for ViTs

Course project (Deep Learning). Replaces every LayerNorm of a compact CIFAR ViT with a statistics-free
point-wise layer and tests whether a **per-layer convex mixture of tanh / erf / softsign** beats the best single curve.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # or use the Colab runtime
pip install -r requirements.txt
python -m tests.test_norms                              # unit tests, CPU, seconds
python train.py --norm mix --fake --epochs 1 --max_steps 5 --workers 0   # smoke test, no download
```

### Google Colab
```python
from google.colab import drive; drive.mount('/content/drive')
!git clone https://github.com/<user>/<repo>.git && cd <repo> && pip install -r requirements.txt
!cd <repo> && python train.py --norm derf --epochs 1 --out_dir /content/drive/MyDrive/dl_results   # time 1 epoch
```
Runs write a checkpoint every epoch and **resume automatically** after a disconnect (same command).
Keep `--out_dir` on Drive so results survive the session.

## Protocol (do not break)
* CIFAR-100: fixed 45k train / 5k validation split (`src/data.py`, split seed 12345, independent of the run seed).
* Tune on **validation only** (`scripts/tune.sh`, equal 3-trial budget per method). The test set is only evaluated
  with `--final_test`, after the tuned values are frozen and committed.
* Seeds 0, 1, 2 for every configuration (add 3, 4 for the primary comparisons if time allows).
* Weight decay is applied to matrix weights only; gamma, beta, alpha, s, phi, eta, kappa get 0 (all methods).

## Reproduce
| what | command |
|---|---|
| unit tests | `python -m tests.test_norms` |
| tuning | `bash scripts/tune.sh ln dyt derf softsign mix` then `python scripts/summarize.py --results results/tuning` |
| Table 1 (Exp. 1) | `bash scripts/run_exp1.sh` |
| controls / depth 12 | add scripts as you implement them (see `configs/README.md`) |

Each run saves `results/<run>/log.json`: per-epoch curves, eval-mode (unaugmented) train loss, GPU name, time per epoch,
number of parameters, and per-layer learned alpha, s and mixture weights.

## Still to implement (yours)
* Control (d): hardened per-layer mixture (argmax of each layer's learned weights, retrain from scratch).
* Per-layer histograms of the pre-activation u (forward hooks) and plots of learned weights vs depth.
* Significance tests (paired differences / confidence intervals over seeds).

## Credits
* Official Derf code: https://github.com/zlab-princeton/Derf (MIT). The layers in `src/norms.py` were written from the
  formulas in Zhu et al. 2025 and Chen et al. 2026; compare them with the official implementation and credit it in the paper.
* ViT: `timm` `VisionTransformer` (Wightman) with a swapped `norm_layer`.
* Starter code was generated with an AI assistant and tested on CPU only; disclose this in the LLM-Use Statement
  and make sure every member understands every line.
