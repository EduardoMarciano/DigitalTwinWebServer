"""Failure raised when a materialized dataset cannot be trusted."""

from __future__ import annotations


class DatasetError(RuntimeError):
    pass
