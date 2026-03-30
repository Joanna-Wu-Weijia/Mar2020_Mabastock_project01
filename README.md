# MambaStock — Qlib Edition

A modification of [MambaStock](https://github.com/Joanna-Wu-Weijia/MambaStock) that replaces the original single-stock CSV workflow with a **multi-stock qlib binary data pipeline** and extends evaluation from basic regression metrics (MSE/RMSE/MAE/R²) to **cross-sectional factor metrics**:

| Metric | Definition |
|--------|-----------|
| **IC** | Mean daily Pearson correlation between predicted score and actual forward return, across stocks |
| **ICIR** | IC / std(daily IC) × √252 — annualised information ratio |
| **RankIC** | Mean daily Spearman rank correlation between predicted score and actual forward return |
| **RankICIR** | RankIC / std(daily RankIC) × √252 |

---

## Repository structure

```
.
├── main.py          # Entry point: CLI args, training loop, evaluation
├── data_loader.py   # Qlib binary data reader and sequence builder
├── mamba.py         # Mamba SSM model (MambaBlock + ResidualBlock + RMSNorm)
├── pscan.py         # Parallel scan (Blelloch algorithm) used inside Mamba
└── requirements.txt
```

---

## Qlib data format expected

```
<qlib_dir>/
├── calendars/
│   └── day.txt              # one trading date per line, e.g. 2020-01-02
├── features/
│   └── sh600000/            # one sub-folder per stock (lowercase)
│       ├── close.day.bin
│       ├── open.day.bin
│       ├── high.day.bin
│       ├── low.day.bin
│       ├── volume.day.bin
│       ├── vwap.day.bin
│       ├── change.day.bin
│       └── factor.day.bin
└── instruments/
    ├── all.txt
    ├── csi300.txt           # stock code  start_date  end_date (tab-separated)
    ├── csi500.txt
    └── ...
```

Each `.day.bin` file is:
- **Bytes 0–3**: `uint32` little-endian — start index into the calendar array
- **Bytes 4+**: `float32` little-endian values, one per trading day from that start index

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Usage

```bash
python main.py \
  --qlib-dir  /path/to/my_qlib_data \
  --universe  csi300 \
  --start-date 2018-01-01 \
  --end-date   2022-12-31 \
  --seq-len   20 \
  --horizon   1 \
  --hidden    64 \
  --layers    2 \
  --epochs    50 \
  --lr        1e-7 \
  --batch-size 512 \
  --use-cuda
```

### All arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--qlib-dir` | *(required)* | Root directory of qlib data |
| `--universe` | `csi300` | Instrument universe (`csi300`, `csi500`, `all`, …) |
| `--features` | open high low close volume vwap change factor | Feature names (must match `.day.bin` file names) |
| `--start-date` | `None` | Start of date range, e.g. `2018-01-01` |
| `--end-date` | `None` | End of date range, e.g. `2022-12-31` |
| `--test-ratio` | `0.2` | Fraction of dates reserved for testing (chronological split) |
| `--seq-len` | `20` | Look-back window length (trading days) fed to Mamba |
| `--horizon` | `1` | Forward-return label horizon (trading days) |
| `--hidden` | `64` | Mamba `d_model` (embedding dimension) |
| `--layers` | `2` | Number of Mamba residual layers |
| `--epochs` | `50` | Training epochs |
| `--lr` | `1e-7` | Adam learning rate |
| `--wd` | `1e-5` | Adam weight decay |
| `--batch-size` | `512` | Mini-batch size |
| `--seed` | `42` | Random seed for reproducibility |
| `--use-cuda` | `False` | Use GPU if available |
| `--no-zscore` | `False` | Disable cross-sectional z-score normalisation |

---

## Model architecture

```
Input (B, seq_len, n_features)
    └─ Linear(n_features → d_model)
    └─ Mamba encoder (n_layers × ResidualBlock)
          ResidualBlock = MambaBlock(RMSNorm(x)) + x
          MambaBlock    = Conv1d → SiLU → SelectiveScan (SSM) → gate
    └─ Take last time-step hidden state  [B, d_model]
    └─ Linear(d_model → 1)
Output (B,)   predicted alpha score
```

Training objective: **MSE** between predicted score and actual `horizon`-day forward return.

---

## Pipeline overview

```
qlib .day.bin files
        │
        ▼
data_loader.build_panel()          # calendar-aligned multi-stock DataFrame
        │
        ▼
cross_sectional_zscore()           # z-score features within each date
        │
        ▼
add_return_label()                 # label = close[t+horizon]/close[t] - 1
        │
        ▼
make_sequences()                   # sliding window → (N, seq_len, n_features)
        │
   chronological split
   ┌────┴────┐
 train      test
   │          │
   ▼          ▼
MambaStockModel  (shared weights across all stocks)
   │
   ▼
compute_ic_metrics()
   IC  |  ICIR  |  RankIC  |  RankICIR
```

---

## Output example

```
Device: cuda

Loading qlib panel data...
  Stocks: 300  |  Dates: 1200
  Applying cross-sectional z-score normalisation...

Building sequences (seq_len=20, horizon=1)...
  Total samples: 340821
  Train samples: 274103  |  Test samples:  66718

Model parameters: 131,201

Training...
--------------------------------------------------------------------
Epoch    1/50  loss=0.002341  [Train]  IC=0.0123  ICIR=0.1847  RankIC=0.0118  RankICIR=0.1763  (n_dates=960)
Epoch   10/50  loss=0.001987  [Train]  IC=0.0312  ICIR=0.4681  RankIC=0.0298  RankICIR=0.4472  (n_dates=960)
...

====================================================================
Final Evaluation
====================================================================
[Train]  IC=0.0421  ICIR=0.6312  RankIC=0.0403  RankICIR=0.6047
[Test ]  IC=0.0318  ICIR=0.4773  RankIC=0.0305  RankICIR=0.4576

====================================================================
Metric              Train         Test
----------------------------------
IC               0.0421       0.0318
ICIR             0.6312       0.4773
RankIC           0.0421       0.0305
RankICIR         0.6047       0.4576
====================================================================
```

---

## Reference

- Original MambaStock: https://github.com/Joanna-Wu-Weijia/MambaStock
- Mamba paper: *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* (Gu & Dao, 2023)
- mamba-minimal: https://github.com/johnma2006/mamba-minimal
- Qlib: https://github.com/microsoft/qlib
