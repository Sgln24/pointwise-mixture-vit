# Do Vision Transformers Benefit from Adaptive Pointwise Normalization Shapes?

Official code for our Deep Learning research paper: *"Do Vision Transformers Benefit from Adaptive Pointwise Normalization Shapes? An Empirical and Mechanistic Study of Layerwise Mixtures"* (Salma Ebrahim, Malak Khaled Hashem, Essam Abdel-Latif — Alamein International University).

This repository evaluates eight normalization layers on a Depth-6 Vision Transformer trained from scratch on CIFAR-100 across three paired seeds (`0, 1, 2`, 24 unified Tesla T4 runs, zero divergences): `ln`, `dyt`, `derf`, `softsign`, `mix_fixed`, `powerf`, `mix2`, and `mix`.

## 1. Setup & Clean-Environment Verification
```bash
git clone [https://github.com/Sgln24/pointwise-mixture-vit.git](https://github.com/Sgln24/pointwise-mixture-vit.git)
cd pointwise-mixture-vit
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Unit tests (CPU, ~seconds)
python -m tests.test_norms

# Smoke test (no CIFAR-100 download)
python train.py --norm mix --fake --epochs 1 --max_steps 5 --workers 0
