"""Expected threat (xT) surface, Karun Singh's published 12x8 grid.

Used for the 'xT' contextual feature (paper section 3.2, citing [37]).
Coordinates follow StatsBomb's 120x80 pitch, attacking left to right.
"""
import json
import urllib.request
from pathlib import Path

import numpy as np

XT_URL = "https://karun.in/blog/data/open_xt_12x8_v1.json"


def load_grid(data_dir):
    path = Path(data_dir) / "xt_grid.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(XT_URL, timeout=30) as r:
            path.write_bytes(r.read())
    grid = np.array(json.loads(path.read_text()))
    if grid.shape != (8, 12):
        raise ValueError(f"unexpected xT grid shape {grid.shape}")
    return grid


def cell_value(grid, x, y):
    """xT value of pitch location (x, y) on StatsBomb's 120x80 pitch."""
    cx = min(11, max(0, int(x / 10.0)))
    cy = min(7, max(0, int(y / 10.0)))
    return grid[cy, cx]
