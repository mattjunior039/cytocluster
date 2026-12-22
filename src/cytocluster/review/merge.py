"""Combine several reviewers' review databases into the project database.

On the cluster each reviewer runs their own ``review-serve`` job writing to a personal SQLite file (two servers
must not share one file on network storage); ``review-merge`` then appends their work to the project database.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

TABLES = ("cluster_label", "purity_vote", "cell_label", "flag", "audit", "custom_class", "slide_review", "heldout_cell",
          "heldout_label")


def merge_db(src: str | Path, dst: str | Path) -> dict[str, int]:
    """Append every row of a reviewer's DB that the project DB does not already contain (idempotent)."""
    from cytocluster.review.app import Store

    Store(str(src))   # brings an older reviewer DB up to the current schema
    Store(str(dst))
    added = {}
    with sqlite3.connect(dst) as con:
        con.execute("ATTACH DATABASE ? AS src", (str(src),))
        for t in TABLES:
            before = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]  # noqa: S608 - fixed table names
            if t in ("custom_class", "heldout_cell"):
                con.execute(f"INSERT OR IGNORE INTO {t} SELECT * FROM src.{t}")  # noqa: S608
            else:
                con.execute(f"INSERT INTO {t} SELECT * FROM src.{t} EXCEPT SELECT * FROM main.{t}")  # noqa: S608
            added[t] = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] - before  # noqa: S608
        con.commit()
        con.execute("DETACH DATABASE src")
    return added
