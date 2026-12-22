import numpy as np

from src.data import make_long, to_panel


def test_prelaunch_rows_dropped_and_real_zeros_kept(raw):
    long = make_long(*raw)
    assert (long["item_id"] == "A").sum() == 21
    b = long[long["item_id"] == "B"]
    assert b["d"].min() == 8 and len(b) == 14
    assert (b["sales"] == 0).sum() == 10  # zeros after launch are demand
    assert long["sales"].sum() == raw[0].filter(like="d_").to_numpy().sum()


def test_price_and_snap_joined_by_week_and_day(raw):
    long = make_long(*raw)
    a = long[long["item_id"] == "A"].set_index("d")
    assert a.loc[7, "sell_price"] == 2.0 and a.loc[8, "sell_price"] == 1.5
    assert a.loc[2, "snap"] == 1 and a.loc[1, "snap"] == 0
    assert long["sell_price"].notna().all()


def test_panel_marks_prelaunch_as_nan(raw):
    p = to_panel(make_long(*raw), raw[1])
    i = p.meta.index[p.meta["item_id"] == "B"][0]
    assert np.isnan(p.sales[i, :7]).all() and p.sales[i, 8] == 5
