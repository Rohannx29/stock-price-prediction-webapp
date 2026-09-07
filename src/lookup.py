"""
Nearest-row lookup with a corrected out-of-range fallback.

The original app looked up "the closest available row at or before a
requested date" like this:

    candidates = X.loc[X.index <= target]
    row = candidates.iloc[[-1]] if not candidates.empty else X.iloc[[-1]]

The fallback (`X.iloc[[-1]]`) is a real bug: it only triggers when *no*
row satisfies `index <= target`, which means the requested date is
*earlier* than every row in the data — yet the fallback silently returns
the *most recent* row, not the earliest. That produces a plausible-looking
prediction for a request that's actually out of range in the opposite
direction from what the fallback implies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def nearest_row_at_or_before(X: pd.DataFrame, target, normalized_index=None):
    """Return the row of `X` whose index is the closest value <= `target`.

    `normalized_index` can be passed as `X.index.normalize()` when `X`'s
    index has a time component but `target` is a plain calendar date;
    otherwise `X.index` is compared directly.

    If no row satisfies `index <= target` (the request predates all
    available data), falls back to the **earliest** row in `X` and reports
    `out_of_range=True` — rather than silently returning the most recent
    row, which was the previous (buggy) behavior.

    Returns (row_df, out_of_range) where row_df is a single-row DataFrame.
    """
    compare_index = normalized_index if normalized_index is not None else X.index
    mask = compare_index <= target
    if not mask.any():
        return X.iloc[[0]], True
    last_pos = int(np.where(mask)[0][-1])
    return X.iloc[[last_pos]], False
