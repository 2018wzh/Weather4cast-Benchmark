# Weather4Cast 2025 — Chronos-2 / Chronos-2-ECHO / Aurora Benchmark

ROI-level probabilistic rainfall forecasting benchmark comparing three pretrained time series models on Weather4Cast 2025 OPERA radar data.

## Models

| Model                    | Type                          | Input                                  | Source                                                                     |
| ------------------------ | ----------------------------- | -------------------------------------- | -------------------------------------------------------------------------- |
| **Chronos-2**      | Pure time series              | ROI statistics + covariates            | [amazon/chronos-2](https://huggingface.co/amazon/chronos-2)                   |
| **Chronos-2-ECHO** | Multimodal (TS + radar image) | ROI stats + radar patches + covariates | [`chronos2-echo`](https://github.com/2018wzh/chronos-echo)                    |
| **Aurora**         | Multimodal foundation model   | Time series + vision modality          | [DecisionIntelligence/Aurora](https://github.com/decisionintelligence/Aurora) |

## Task

```
Past 1h radar rain rate (4 frames × 15min, 252×252 grid)
    → Future 4h cumulative rainfall probability distribution (64 bins)
```

## Quick Start

```bash
# 1. Install dependencies
pip install -e .

# 2. Install model packages
pip install "chronos2-echo @ git+https://github.com/2018wzh/chronos-echo.git"
pip install aurora-model==0.2.0

# 3. Validate data
python scripts/check_data.py

# 4. Smoke test
python scripts/test_smoke.py

# 5. Train
python scripts/train.py --model chronos2_echo --epochs 50

# 6. Evaluate
python scripts/evaluate.py --checkpoint outputs/chronos2_echo/best.ckpt --model chronos2_echo
```

## Data

OPERA radar rain rates from Weather4Cast 2025, organized as H5 files:

```
data/
  2019/OPERA/   # train + val rates for all regions
  2020/OPERA/   # train + val rates for all regions
  static/       # lat-long + topography per region
```

- **Format**: `(T, 1, 252, 252)` float64 rain rates (mm/h), 15-min intervals
- **Fill values**: `-8888000`, `-9999000` (masked to 0)
- **Train regions**: boxi_0015, boxi_0034, boxi_0076
- **Val regions**: roxi_0004, roxi_0005, roxi_0006, roxi_0007
- **Input window**: 4 frames (1 hour)
- **Target window**: 16 frames (4 hours) → cumulative scalar

## Project Structure

```
Weather4cast-Benchmark/
├── configs/default.yaml          # Global configuration
├── src/
│   ├── data/
│   │   ├── h5_reader.py          # H5 file I/O
│   │   └── dataset.py            # PyTorch Dataset
│   ├── models/
│   │   ├── components.py         # DistributionHead, CRPS/CE loss
│   │   ├── image_encoder.py      # CNN + temporal aggregator
│   │   ├── echo_adapter.py       # Cross-attention + event gate
│   │   ├── chronos2_model.py     # Chronos-2 wrapper
│   │   ├── chronos2_echo_model.py # Chronos-2-ECHO wrapper
│   │   └── aurora_model.py       # Aurora wrapper
│   ├── metrics/
│   │   └── rainfall_metrics.py   # CRPS, MAE, bucket metrics
│   └── trainer.py                # Lightning training module
├── scripts/
│   ├── inspect_h5.py             # H5 structure inspection
│   ├── check_data.py             # Data validation
│   ├── test_smoke.py             # Full pipeline smoke test
│   ├── train.py                  # Training entry point
│   └── evaluate.py               # Evaluation entry point
└── notebooks/                    # Analysis notebooks
```

## Metrics

| Metric           | Description                                   |
| ---------------- | --------------------------------------------- |
| **CRPS**   | Continuous Ranked Probability Score (primary) |
| MAE              | Mean absolute error of expected value         |
| RMSE             | Root mean squared error                       |
| Rainy-MAE        | MAE on rainy samples only (y > 0)             |
| Heavy-Recall     | Recall for heavy rain (y > threshold)         |
| Region-wise CRPS | Per-region CRPS for generalization analysis   |

Rainfall intensity buckets:

| Category      | Range        |
| ------------- | ------------ |
| No rain       | y = 0        |
| Light rain    | 0 < y ≤ 0.5 |
| Moderate rain | 0.5 < y ≤ 2 |
| Heavy rain    | 2 < y ≤ 5   |
| Extreme rain  | y > 5        |

## Configuration

Edit `configs/default.yaml` to adjust:

- `data.input_steps` / `data.target_steps` — window sizes
- `regions.train` / `regions.val` — region splits
- `bins.num` / `bins.max_val` — rainfall distribution bins
- `training.batch_size` / `training.learning_rate` — training hyperparams
- `chronos2_echo.image_encoder` — image backbone selection
- `loss.weighted_ce` / `loss.discrete_crps` — loss weights

## Experiments

| # | Model                    | Mode                 |
| - | ------------------------ | -------------------- |
| 1 | Chronos-2                | zero-shot            |
| 2 | Chronos-2                | fine-tuned           |
| 3 | Aurora                   | zero-shot            |
| 4 | Aurora                   | fine-tuned           |
| 5 | Chronos-2-ECHO           | zero-shot            |
| 6 | **Chronos-2-ECHO** | **fine-tuned** |

Ablations: w/o image encoder, w/o event gate, w/o covariates, CE-only, CRPS-only.
