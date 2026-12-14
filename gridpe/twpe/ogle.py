"""OGLE-III LMC long-period variables (Soszynski et al. 2009, AcA 59, 239).

Catalogue files and cached light curves are read from the original repository
(<repo root>/data/observed/ogle3_lpv) unless TWPE_DATA points elsewhere. Missing light
curves are downloaded from the OGLE FTP server and cached.

Light-curve files: three whitespace columns, HJD-2450000 (days), I magnitude, error.
Period files (Miras.dat, SRVs.dat, OSARGs.dat): ID, I_mean, V_mean?, P1, A1, P2, A2, P3, A3.
"""
import os
import random
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("TWPE_DATA",
                               HERE.parent.parent / "data" / "observed" / "ogle3_lpv"))
BASE_URL = "https://ftp.astrouw.edu.pl/ogle/ogle3/OIII-CVS/lmc/lpv/phot/I"
TYPES = ("Mira", "SRV", "OSARG")


def parse_ident(path=None):
    stars = []
    with open(path or DATA_DIR / "ident.dat") as f:
        for line in f:
            p = line.split()
            if len(p) >= 4 and p[3] in TYPES:
                stars.append({"id": p[0], "type": p[3]})
    return stars


def parse_periods():
    """{star_id: {'P1', 'A1', 'I_mean'}} for all three classes (OSARGs included)."""
    out = {}
    for name in ("Miras.dat", "SRVs.dat", "OSARGs.dat"):
        with open(DATA_DIR / name) as f:
            for line in f:
                p = line.split()
                try:
                    out[p[0]] = {"P1": float(p[3]), "A1": float(p[4]), "I_mean": float(p[1])}
                except (IndexError, ValueError):
                    continue
    return out


def sample_ids(n_per=50, seed=42):
    """The original notebook's sample: random.seed(seed); random.sample per class, in the
    order Mira, SRV, OSARG. Kept identical so v1 and v2 numbers refer to the same stars."""
    stars = parse_ident()
    random.seed(seed)
    out = []
    for typ in TYPES:
        out += [(s["id"], typ) for s in random.sample([s for s in stars if s["type"] == typ], n_per)]
    return out


def load_lc(star_id, download=True):
    """(t, mag, err) sorted by time; exact duplicate timestamps are averaged."""
    path = DATA_DIR / "phot_I" / f"{star_id}.dat"
    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{BASE_URL}/{star_id}.dat", path)
    a = np.loadtxt(path, usecols=(0, 1, 2), ndmin=2)
    a = a[np.argsort(a[:, 0], kind="stable")]
    t, inv = np.unique(a[:, 0], return_inverse=True)
    if len(t) < len(a):
        cnt = np.bincount(inv)
        mag = np.bincount(inv, a[:, 1]) / cnt
        err = np.sqrt(np.bincount(inv, a[:, 2] ** 2)) / cnt
        return t, mag, err
    return a[:, 0], a[:, 1], a[:, 2]


def load_sample(n_per=50, seed=42, min_points=50):
    """List of dicts (id, type, t, mag, err, P1, A1) for the reproducible sample."""
    periods = parse_periods()
    out = []
    for sid, typ in sample_ids(n_per, seed):
        t, mag, err = load_lc(sid)
        if len(t) < min_points:
            print(f"  skip {sid}: only {len(t)} points")
            continue
        per = periods.get(sid, {})
        out.append(dict(id=sid, type=typ, t=t, mag=mag, err=err,
                        P1=per.get("P1", np.nan), A1=per.get("A1", np.nan)))
    return out
