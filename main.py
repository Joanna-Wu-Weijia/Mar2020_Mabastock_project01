"""
MambaStock – modified for qlib binary data with cross-sectional evaluation.

Metrics reported:
  IC      – mean Pearson correlation between predicted score and actual
             forward return, computed cross-sectionally per date
  ICIR    – IC / std(daily IC)  (annualised: * sqrt(252))
  RankIC  – mean Spearman rank correlation per date
  RankICIR– RankIC / std(daily RankIC)  (annualised)

Usage
-----
python main.py  # qlib data defaults to ~/Desktop/my_qlib_data

Optional explicit paths / flags, e.g.:

python main.py --qlib-dir ~/Desktop/my_qlib_data \\
               --universe csi300 \\
               --start-date 2020-01-04 \\
               --end-date   2026-03-20 \\
               --test-ratio 0.2 \\
               --seq-len 20 \\
               --horizon 1 \\
               --hidden 64 \\
               --layers 2 \\
               --epochs 50 \\
               --lr 1e-7 \\
               --batch-size 512
"""

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from data_loader import (
    DEFAULT_FEATURES,
    add_return_label,
    build_panel,
    cross_sectional_zscore,
    make_sequences,
)
from mamba import Mamba, MambaConfig

_DEFAULT_QLIB_DIR = str(Path.home() / "Desktop" / "my_qlib_data")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="MambaStock with qlib data")
    p.add_argument('--qlib-dir', type=str, default=_DEFAULT_QLIB_DIR,
                   help='Root directory of qlib data (default: ~/Desktop/my_qlib_data)')
    p.add_argument('--universe', type=str, default='csi300',
                   help='Instrument universe, e.g. csi300, csi500, all')
    p.add_argument('--features', type=str, nargs='+', default=DEFAULT_FEATURES,
                   help='Feature names to use (must match .day.bin file names)')
    p.add_argument('--start-date', type=str, default='2020-01-04',
                   help='ISO start date (default: 2020-01-04)')
    p.add_argument('--end-date', type=str, default='2026-03-20',
                   help='ISO end date (default: 2026-03-20)')
    p.add_argument('--test-ratio', type=float, default=0.2,
                   help='Fraction of dates held out for test (chronological split)')
    p.add_argument('--seq-len', type=int, default=20,
                   help='Look-back window length fed to Mamba')
    p.add_argument('--horizon', type=int, default=1,
                   help='Forward-return horizon in trading days')
    p.add_argument('--hidden', type=int, default=64, help='Mamba d_model')
    p.add_argument('--layers', type=int, default=2,  help='Number of Mamba layers')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--lr', type=float, default=1e-7, help='Learning rate (default: 1e-7)')
    p.add_argument('--wd', type=float, default=1e-5, help='Weight decay')
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--num-workers', type=int, default=4,
                   help='DataLoader worker processes for parallel data loading')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--use-cuda', action='store_true')
    p.add_argument('--no-zscore', action='store_true',
                   help='Disable cross-sectional z-score normalisation')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class MambaStockModel(nn.Module):
    """
    Mamba encoder + linear head.
    Input  : (B, seq_len, n_features)
    Output : (B,)  – predicted alpha score
    """

    def __init__(self, n_features: int, d_model: int, n_layers: int):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        cfg = MambaConfig(d_model=d_model, n_layers=n_layers)
        self.mamba = Mamba(cfg)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        # x : (B, L, F)
        x = self.input_proj(x)          # (B, L, d_model)
        x = self.mamba(x)               # (B, L, d_model)
        x = self.head(x[:, -1, :])      # last time-step -> (B, 1)
        return x.squeeze(-1)            # (B,)


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class StockDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_ic_metrics(
    pred: np.ndarray,
    label: np.ndarray,
    dates: np.ndarray,
) -> dict:
    """
    Compute IC, ICIR, RankIC, RankICIR from per-sample predictions.

    For each trading date the Pearson correlation (IC) and Spearman rank
    correlation (RankIC) between predicted scores and actual forward returns
    are computed across all stocks available on that date.  The mean and
    information ratio (mean / std) are then reported over all dates,
    annualised by sqrt(252).

    Vectorised implementation: builds a DataFrame, groups by date, and
    computes both metrics in a single pandas pass instead of a per-date
    Python loop with scipy calls.  Spearman rank correlation is computed
    as Pearson correlation on the within-date ranks (equivalent result,
    much faster because it avoids repeated scipy.spearmanr overhead).

    Parameters
    ----------
    pred   : predicted score for each sample
    label  : actual forward return for each sample
    dates  : trading date for each sample

    Returns
    -------
    dict with keys: IC, ICIR, RankIC, RankICIR, n_dates
    """
    df = pd.DataFrame({'date': dates, 'pred': pred, 'label': label})

    # Within each date, also compute ranks for RankIC
    df['pred_rank']  = df.groupby('date')['pred'].rank()
    df['label_rank'] = df.groupby('date')['label'].rank()

    def _corr(g):
        if len(g) < 2:
            return pd.Series({'ic': np.nan, 'ric': np.nan})
        ic  = g['pred'].corr(g['label'])            # Pearson IC
        ric = g['pred_rank'].corr(g['label_rank'])  # Spearman RankIC via rank-Pearson
        return pd.Series({'ic': ic, 'ric': ric})

    daily = df.groupby('date').apply(_corr).dropna()
    daily_ic      = daily['ic'].values.astype(np.float64)
    daily_rank_ic = daily['ric'].values.astype(np.float64)

    sqrt_t = np.sqrt(252)  # annualisation factor

    ic_mean   = daily_ic.mean()
    ic_std    = daily_ic.std() + 1e-12
    ric_mean  = daily_rank_ic.mean()
    ric_std   = daily_rank_ic.std() + 1e-12

    return {
        'IC':       ic_mean,
        'ICIR':     ic_mean / ic_std * sqrt_t,
        'RankIC':   ric_mean,
        'RankICIR': ric_mean / ric_std * sqrt_t,
        'n_dates':  len(daily_ic),
    }


def print_metrics(tag: str, metrics: dict):
    print(
        f"[{tag}]  IC={metrics['IC']:.4f}  ICIR={metrics['ICIR']:.4f}  "
        f"RankIC={metrics['RankIC']:.4f}  RankICIR={metrics['RankICIR']:.4f}  "
        f"(n_dates={metrics['n_dates']})"
    )


# ---------------------------------------------------------------------------
# Training / evaluation helpers
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimiser: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler,
) -> float:
    """
    One full pass over the training set.

    Uses Automatic Mixed Precision (AMP) when a CUDA device is available:
    - torch.amp.autocast  – runs forward pass in float16, saving memory and
                            boosting throughput on Tensor Core GPUs
    - GradScaler          – scales the loss to prevent float16 underflow in
                            the backward pass, then unscales before the step

    set_to_none=True in zero_grad is slightly faster than filling with zeros
    because it skips the memset and lets PyTorch skip gradient accumulation
    for unused parameters.

    non_blocking=True overlaps CPU→GPU transfers with computation when
    pin_memory=True is set on the DataLoader.
    """
    model.train()
    use_amp = device.type == 'cuda'
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            pred = model(X_batch)
            loss = F.mse_loss(pred, y_batch)
        optimiser.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimiser)
        scaler.update()
        total_loss += loss.item() * len(y_batch)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def predict_all(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    use_amp = device.type == 'cuda'
    preds = []
    for X_batch, _ in loader:
        X_batch = X_batch.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            preds.append(model(X_batch).float().cpu().numpy())
    return np.concatenate(preds)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device('cuda' if args.use_cuda and torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # ------------------------------------------------------------------
    # 1. Load and preprocess data
    # ------------------------------------------------------------------
    print("\nLoading qlib panel data...")
    panel = build_panel(
        qlib_dir=args.qlib_dir,
        universe=args.universe,
        features=args.features,
        start_date=args.start_date,
        end_date=args.end_date,
    )
    n_stocks = panel.index.get_level_values('stock').nunique()
    n_dates  = panel.index.get_level_values('date').nunique()
    print(f"  Stocks: {n_stocks}  |  Dates: {n_dates}")

    # Cross-sectional z-score normalisation
    if not args.no_zscore:
        print("  Applying cross-sectional z-score normalisation...")
        panel = cross_sectional_zscore(panel, args.features)

    # Add forward-return label
    panel = add_return_label(panel, price_col='close', horizon=args.horizon)

    # ------------------------------------------------------------------
    # 2. Build sequences
    # ------------------------------------------------------------------
    print(f"\nBuilding sequences (seq_len={args.seq_len}, horizon={args.horizon})...")
    X, y, dates, stocks = make_sequences(
        panel,
        feature_cols=args.features,
        label_col='label',
        seq_len=args.seq_len,
    )
    print(f"  Total samples: {len(y)}")

    # Chronological train/test split on dates
    all_dates = np.unique(dates)
    n_test_dates = max(1, int(len(all_dates) * args.test_ratio))
    split_date = all_dates[-n_test_dates]

    train_mask = dates < split_date
    test_mask  = dates >= split_date

    X_train, y_train, dates_train = X[train_mask], y[train_mask], dates[train_mask]
    X_test,  y_test,  dates_test  = X[test_mask],  y[test_mask],  dates[test_mask]
    print(f"  Train samples: {train_mask.sum()}  |  Test samples: {test_mask.sum()}")
    print(f"  Train end: {dates_train.max()}  |  Test start: {dates_test.min()}")

    # ------------------------------------------------------------------
    # 3. DataLoaders
    # ------------------------------------------------------------------
    pin = device.type == 'cuda'
    train_loader = DataLoader(
        StockDataset(X_train, y_train),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,   # parallel prefetching
        pin_memory=pin,                 # page-locked memory for faster GPU transfer
        persistent_workers=args.num_workers > 0,
    )
    test_loader = DataLoader(
        StockDataset(X_test, y_test),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=args.num_workers > 0,
    )

    # ------------------------------------------------------------------
    # 4. Model & optimiser
    # ------------------------------------------------------------------
    n_features = X.shape[2]
    model = MambaStockModel(
        n_features=n_features,
        d_model=args.hidden,
        n_layers=args.layers,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel parameters: {total_params:,}")

    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    # GradScaler is a no-op on CPU; enabled=True only matters for CUDA AMP
    scaler = torch.amp.GradScaler(device=device.type, enabled=device.type == 'cuda')

    # ------------------------------------------------------------------
    # 5. Training loop
    # ------------------------------------------------------------------
    print("\nTraining...\n" + "-" * 68)
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimiser, device, scaler)

        if epoch % 10 == 0 or epoch == 1:
            train_pred = predict_all(model, train_loader, device)
            train_m = compute_ic_metrics(train_pred, y_train, dates_train)
            print(
                f"Epoch {epoch:>4d}/{args.epochs}  loss={train_loss:.6f}  ",
                end='',
            )
            print_metrics('Train', train_m)

    # ------------------------------------------------------------------
    # 6. Final evaluation
    # ------------------------------------------------------------------
    print("\n" + "=" * 68)
    print("Final Evaluation")
    print("=" * 68)

    test_pred  = predict_all(model, test_loader,  device)
    train_pred = predict_all(model, train_loader, device)

    test_m  = compute_ic_metrics(test_pred,  y_test,  dates_test)
    train_m = compute_ic_metrics(train_pred, y_train, dates_train)

    print_metrics('Train', train_m)
    print_metrics('Test ', test_m)

    # ------------------------------------------------------------------
    # 7. Summary table
    # ------------------------------------------------------------------
    print("\n" + "=" * 68)
    print(f"{'Metric':<12} {'Train':>12} {'Test':>12}")
    print("-" * 38)
    for key in ('IC', 'ICIR', 'RankIC', 'RankICIR'):
        print(f"{key:<12} {train_m[key]:>12.4f} {test_m[key]:>12.4f}")
    print("=" * 68)

    return test_m


if __name__ == '__main__':
    main()
