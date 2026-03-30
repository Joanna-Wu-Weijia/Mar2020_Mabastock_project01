"""
Qlib binary data loader.

Qlib stores daily stock data under:
  <qlib_dir>/
    calendars/day.txt          – one trading date per line (YYYY-MM-DD)
    features/<stock>/          – e.g. sh600000/close.day.bin
    instruments/<universe>.txt – stock code, start_date, end_date (tab-separated)

Each .day.bin file:
  bytes 0-3  : uint32 little-endian – calendar start index
  bytes 4+   : float32 little-endian values, one per trading day
"""

import os
import struct
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

# Default features available in standard qlib data
DEFAULT_FEATURES = ['open', 'high', 'low', 'close', 'volume', 'vwap', 'change', 'factor']


# ---------------------------------------------------------------------------
# Low-level readers
# ---------------------------------------------------------------------------

def read_calendar(qlib_dir: str) -> pd.DatetimeIndex:
    """Return the full trading calendar as a DatetimeIndex."""
    path = Path(qlib_dir) / 'calendars' / 'day.txt'
    dates = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    return pd.DatetimeIndex(dates)


def read_instruments(qlib_dir: str, universe: str = 'csi300') -> List[str]:
    """
    Return list of unique stock codes (lowercase) in the given universe.
    Falls back to 'all.txt' if the requested file doesn't exist.
    """
    inst_dir = Path(qlib_dir) / 'instruments'
    path = inst_dir / f'{universe}.txt'
    if not path.exists():
        path = inst_dir / 'all.txt'
    if not path.exists():
        raise FileNotFoundError(f"No instruments file found in {inst_dir}")

    stocks = set()
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                stocks.add(parts[0].lower())   # e.g. SH600000 -> sh600000
    return sorted(stocks)


def read_bin_file(file_path: str, n_calendar: int) -> Tuple[int, np.ndarray]:
    """
    Read a single .day.bin file.

    Returns
    -------
    start_index : int   – index into the full calendar where data starts
    data        : np.ndarray[float32]
    """
    with open(file_path, 'rb') as f:
        header = f.read(4)
        if len(header) < 4:
            return 0, np.array([], dtype=np.float32)
        start_index = struct.unpack('<I', header)[0]
        data = np.frombuffer(f.read(), dtype='<f4').copy()
    return int(start_index), data


# ---------------------------------------------------------------------------
# Stock-level loader
# ---------------------------------------------------------------------------

def load_stock_features(
    qlib_dir: str,
    stock: str,
    features: List[str],
    calendar: pd.DatetimeIndex,
) -> Optional[pd.DataFrame]:
    """
    Load all requested features for one stock into a DataFrame aligned to
    the full calendar.  Missing values become NaN.  Returns None if the
    stock directory does not exist.
    """
    stock_dir = Path(qlib_dir) / 'features' / stock
    if not stock_dir.exists():
        return None

    n = len(calendar)
    arrays = {}
    for feat in features:
        bin_path = stock_dir / f'{feat}.day.bin'
        if not bin_path.exists():
            arrays[feat] = np.full(n, np.nan, dtype=np.float32)
            continue
        start_idx, data = read_bin_file(str(bin_path), n)
        arr = np.full(n, np.nan, dtype=np.float32)
        end_idx = min(start_idx + len(data), n)
        length = end_idx - start_idx
        if length > 0:
            arr[start_idx:end_idx] = data[:length]
        arrays[feat] = arr

    return pd.DataFrame(arrays, index=calendar)


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------

def build_panel(
    qlib_dir: str,
    universe: str = 'csi300',
    features: Optional[List[str]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Build a panel DataFrame with MultiIndex (date, stock) and one column per
    feature.  Stocks that are entirely NaN within the date range are dropped.

    Parameters
    ----------
    qlib_dir  : path to qlib data root
    universe  : instrument universe (e.g. 'csi300', 'csi500', 'all')
    features  : list of feature names; defaults to DEFAULT_FEATURES
    start_date, end_date : optional ISO-8601 date strings to slice the calendar

    Returns
    -------
    pd.DataFrame with MultiIndex (date, stock)
    """
    if features is None:
        features = DEFAULT_FEATURES

    calendar = read_calendar(qlib_dir)
    stocks = read_instruments(qlib_dir, universe)

    # Date-range filter
    mask = np.ones(len(calendar), dtype=bool)
    if start_date:
        mask &= calendar >= pd.Timestamp(start_date)
    if end_date:
        mask &= calendar <= pd.Timestamp(end_date)
    cal_slice = calendar[mask]

    frames = []
    for stock in stocks:
        df = load_stock_features(qlib_dir, stock, features, calendar)
        if df is None:
            continue
        df_slice = df.loc[cal_slice]
        # Drop stocks that have no data at all in the date range
        if df_slice.isnull().all().all():
            continue
        df_slice = df_slice.copy()
        df_slice.index.name = 'date'
        df_slice['stock'] = stock
        frames.append(df_slice)

    if not frames:
        raise ValueError(
            f"No stock data found in '{qlib_dir}' for universe='{universe}' "
            f"between {start_date} and {end_date}."
        )

    panel = pd.concat(frames)
    panel = panel.reset_index().set_index(['date', 'stock']).sort_index()
    return panel


# ---------------------------------------------------------------------------
# Label generation
# ---------------------------------------------------------------------------

def add_return_label(
    panel: pd.DataFrame,
    price_col: str = 'close',
    horizon: int = 1,
    label_col: str = 'label',
) -> pd.DataFrame:
    """
    Add a forward-return label column.

    label[t] = close[t + horizon] / close[t] - 1  (per stock)

    Rows whose label is NaN (end of series) are dropped.
    """
    panel = panel.copy()

    def _fwd_return(grp):
        grp[label_col] = grp[price_col].pct_change(horizon).shift(-horizon)
        return grp

    panel = panel.groupby(level='stock', group_keys=False).apply(_fwd_return)
    panel = panel.dropna(subset=[label_col])
    return panel


# ---------------------------------------------------------------------------
# Sequence dataset helper
# ---------------------------------------------------------------------------

def make_sequences(
    panel: pd.DataFrame,
    feature_cols: List[str],
    label_col: str = 'label',
    seq_len: int = 20,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert panel data into fixed-length input sequences for the Mamba model.

    For each (stock, date) row t we take the window [t-seq_len+1, t] of
    feature values as the input and the label at t as the target.

    Rows where any feature in the window is NaN are dropped.

    Returns
    -------
    X      : (N, seq_len, n_features)  float32
    y      : (N,)                      float32
    dates  : (N,)                      np.datetime64
    stocks : (N,)                      str
    """
    feature_arrays = []   # per stock
    label_arrays = []
    date_arrays = []
    stock_arrays = []

    dates_all = panel.index.get_level_values('date').unique()
    date_to_pos = {d: i for i, d in enumerate(dates_all)}

    for stock, grp in panel.groupby(level='stock'):
        grp = grp.sort_index(level='date')
        feat = grp[feature_cols].values.astype(np.float32)  # (T, F)
        lab = grp[label_col].values.astype(np.float32)      # (T,)
        dates = grp.index.get_level_values('date').values    # (T,)

        T = len(feat)
        for i in range(seq_len - 1, T):
            window = feat[i - seq_len + 1: i + 1]           # (seq_len, F)
            if np.isnan(window).any():
                continue
            feature_arrays.append(window)
            label_arrays.append(lab[i])
            date_arrays.append(dates[i])
            stock_arrays.append(stock)

    if not feature_arrays:
        raise ValueError("No valid sequences found. Check data and seq_len.")

    X = np.stack(feature_arrays)            # (N, seq_len, F)
    y = np.array(label_arrays, dtype=np.float32)
    dates_out = np.array(date_arrays)
    stocks_out = np.array(stock_arrays)
    return X, y, dates_out, stocks_out


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def cross_sectional_zscore(panel: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """
    Z-score each feature cross-sectionally (within each date) so that the
    model sees comparable magnitudes across stocks.
    """
    panel = panel.copy()

    def _zscore(grp):
        for c in cols:
            mu = grp[c].mean()
            sigma = grp[c].std()
            if sigma > 1e-8:
                grp[c] = (grp[c] - mu) / sigma
            else:
                grp[c] = 0.0
        return grp

    panel = panel.groupby(level='date', group_keys=False).apply(_zscore)
    return panel
