"""
Forward fill and backward fill for data ordered in time.

Forward fill  : each NaN takes the last observed value before it.
Backward fill : each NaN takes the next observed value after it.

APIs
----
ForwardFill(df, sort_by, columns=None, limit=None, group_by=None)    TODO
BackwardFill(df, sort_by, columns=None, limit=None, group_by=None)   TODO

Planned
-------
Sort by `sort_by` (the time column) first, fill within each `group_by` group,
and stop after `limit` consecutive NaNs. Backward fill uses later values, so on
a time split it must not carry test values into train rows.
"""


def ForwardFill(df, sort_by, columns=None, limit=None, group_by=None):
    # TODO: forward fill after sorting by time (pandas DataFrame.ffill).
    raise NotImplementedError("TODO: ForwardFill")


def BackwardFill(df, sort_by, columns=None, limit=None, group_by=None):
    # TODO: backward fill after sorting by time (pandas DataFrame.bfill).
    raise NotImplementedError("TODO: BackwardFill")
