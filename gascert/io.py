"""Resumable row-by-row CSV output."""
import os

import pandas as pd


class ResumableCSV:
    def __init__(self, path, columns, key):
        self.path, self.columns, self.key = path, list(columns), list(key)
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        if os.path.exists(path):
            prev = pd.read_csv(path)
            self.done = set(map(tuple, prev[self.key].astype(str).values.tolist()))
        else:
            pd.DataFrame(columns=self.columns).to_csv(path, index=False)
            self.done = set()

    def is_done(self, **kv):
        return tuple(str(kv[k]) for k in self.key) in self.done

    def append(self, row):
        pd.DataFrame([row])[self.columns].to_csv(self.path, mode='a', header=False, index=False)
        self.done.add(tuple(str(row[k]) for k in self.key))


def drop_orphan_rows(path, runs, key):
    """Remove rows of a per-query CSV whose run is not recorded as done in `runs`.

    Drivers append a run's query rows first and mark the run done second, so a process killed
    in between leaves query rows for a run that will be repeated on resume. Calling this before
    resuming keeps the query file free of duplicates. The file is rewritten only if needed."""
    if not os.path.exists(path):
        return 0
    q = pd.read_csv(path)
    keep = [tuple(r) in runs.done for r in q[list(key)].astype(str).values.tolist()]
    n_orphan = len(q) - sum(keep)
    if n_orphan:
        q[keep].to_csv(path, index=False)
    return n_orphan
