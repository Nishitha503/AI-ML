# CIFAR-10 Image Classification — Assessment 1

Controlled PyTorch investigation of neural network architecture, regularisation, data augmentation, and model complexity on CIFAR-10.

## Contents
- `CIFAR10_Assessment1.ipynb` — Executed Jupyter Notebook with code, tables, embedded figures, and critical analysis for Exercises 1–4.
- `report.md` — Full written coursework report with experimental tables, figures, and analysis.
- `run_experiments.py` — Reproducible CLI script to run all exercises (`python run_experiments.py --epochs 15`).
- `src/` — Modular dataset splitting/normalisation (`data.py`), neural architectures (`models.py`), training/evaluation engine (`engine.py`), and plotting utilities (`plotting.py`).
- `results/metrics.json` — Recorded per-epoch and summary metrics across all 10 trained models.
- `figures/` — Generated plots for Exercises 1–4.

## Quick Start
```bash
pip install -r requirements.txt
python run_experiments.py --epochs 15
```
(CIFAR-10 is automatically downloaded to `data/` on first run.)

## Contributors
- [@Nishitha503](https://github.com/Nishitha503) (Nishitha Shehara De Alwis)
- [@Shamika004](https://github.com/Shamika004) (Shamika Madushan)
- [@samindi2003](https://github.com/samindi2003)
- [@sharangigallage4-beep](https://github.com/sharangigallage4-beep)

