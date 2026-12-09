"""The distillation corpora, their splits and their Chronos-2 labels (cache/).

    python -m distloss corpus [all | general | matched | series_split | loo]
    python -m distloss label  [all | general | matched]          (GPU recommended)

    cache/corpora/general_window.npz     Time-300B healthcare: 3 % of all windows (seed 42), split 80/20 by window
    cache/corpora/matched_window.npz     type-matched corpus: 2 379 windows per type (seed 42), split 80/20 by window
    cache/labels/<corpus>_window_chronos2.npz   Chronos-2 on those windows (train_mu, train_d, val_mu, val_d)
    cache/splits/{matched,general}_series.npz   the same windows and labels split 80/20 by series (seed 42)
    cache/splits/loo_<type>.npz          the type-matched corpus without one type (leave-one-type-out conditions)

Every window holds up to 60 steps of history (at least 30), left-padded with NaN, and 7 target steps; each series is
z-scored over its whole length. The procedures are those of the original code, unchanged (same seeds, same order).
"""

import pickle

import torch  # noqa: F401  (before numpy: see distloss/__init__.py)

import numpy as np

from distloss.config import CACHE_DIR, CONTEXT, HORIZON, KINDS, MIN_CONTEXT, RAW_DIR, SPLIT_SEED
from distloss.data.prepare import MATCHED_SERIES

W, CTX, H = MIN_CONTEXT, CONTEXT, HORIZON
DISTILL_FRACTION = 0.03
PER_KIND = 2379                                   # 5 x 2379 = 11 895 windows, the size of the Time-300B sample
CORPORA, LABELS, SPLITS = CACHE_DIR / "corpora", CACHE_DIR / "labels", CACHE_DIR / "splits"
TIME300B = RAW_DIR / "time300b" / "healthcare"
#: the old type names inside the matched series (kept as written by the corpus builder) -> evaluation dataset names
OLD_KIND = {"covid": "covid", "heart_rate": "heart_rate", "ira": "ari", "nacimientos": "births", "urgencias": "emergency"}
NEW_KIND = {v: k for k, v in OLD_KIND.items()}


def _save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    print(f"  wrote {path.relative_to(CACHE_DIR.parent)}")


# ── the general corpus: Time-300B healthcare ─────────────────────────────────────────────────────────────────────

def time300b_sequences():
    """(sequences z-scored over their length, float32; subset (folder) of every sequence)."""
    from distloss.third_party.time_moe_datasets.time_moe_dataset import TimeMoEDataset
    if not TIME300B.is_dir():
        raise FileNotFoundError(f"{TIME300B} not found: run `python -m distloss data download --sources time300b`")
    ds = TimeMoEDataset(data_folder=str(TIME300B), normalization_method="zero")
    seqs = [ds[i] for i in range(len(ds))]
    keep = [i for i, s in enumerate(seqs) if not np.all(np.isnan(s))]
    if len(keep) != len(seqs):
        raise RuntimeError("all-NaN sequences in Time-300B healthcare: the subset of each series is not the folder order")
    raw = TimeMoEDataset(data_folder=str(TIME300B))
    subset = np.empty(len(seqs), dtype=object)
    for k, d in enumerate(raw.datasets):
        subset[raw.cumsum_lengths[k]:raw.cumsum_lengths[k + 1]] = d.data_path.replace("\\", "/").rstrip("/").split("/")[-1]
    return [np.asarray(s, dtype=np.float32) for s in seqs], subset


def general_window_split():
    """The windows of the short protocol on Time-300B: of all windows with 30 + 7 steps (stride 1), 3 % drawn with
    seed 42, split 80/20 at random (seed 42); each with its history extended back to 60 steps."""
    from sklearn.model_selection import train_test_split
    seqs, subset = time300b_sequences()
    sid, start = [], []
    for i, s in enumerate(seqs):
        n = len(s) - W - H + 1
        if n > 0:
            sid.append(np.full(n, i))
            start.append(np.arange(n))
    sid, start = np.concatenate(sid), np.concatenate(start)
    pick = np.random.default_rng(SPLIT_SEED).choice(len(sid), size=int(np.floor(len(sid) * DISTILL_FRACTION)),
                                                    replace=False)
    tr, va = train_test_split(pick, test_size=0.2, shuffle=True, random_state=SPLIT_SEED)

    def build(idx):
        X = np.full((len(idx), CTX), np.nan, dtype=np.float32)
        y = np.empty((len(idx), H), dtype=np.float32)
        for k, j in enumerate(idx):
            s, e = seqs[sid[j]], start[j] + W
            c = s[max(0, e - CTX):e]
            X[k, CTX - len(c):] = c
            y[k] = s[e:e + H]
        return X, y

    (Xtr, ytr), (Xva, yva) = build(tr), build(va)
    return dict(X_tr=Xtr, y_tr=ytr, X_va=Xva, y_va=yva, series_tr=sid[tr], series_va=sid[va],
                kind_tr=subset[sid[tr]].astype(str), kind_va=subset[sid[va]].astype(str))


# ── the type-matched corpus ──────────────────────────────────────────────────────────────────────────────────────

def runs(v):
    """r[t]: number of consecutive finite values ending at t."""
    r = np.zeros(len(v), dtype=int)
    c = 0
    for t, ok in enumerate(np.isfinite(v)):
        c = c + 1 if ok else 0
        r[t] = c
    return r


def matched_series() -> list:
    """The series of the type-matched corpus (data/processed/matched_series.pkl)."""
    with open(MATCHED_SERIES, "rb") as f:
        return pickle.load(f)


def matched_window_split():
    """2 379 windows per type, drawn with seed 42 among all the valid windows (a run of at least 30 observed steps
    and 7 observed targets), shuffled and split 80/20."""
    S = matched_series()
    rng = np.random.default_rng(SPLIT_SEED)
    X, Y, K, I = [], [], [], []
    R = {}
    for kind in [NEW_KIND[k] for k in KINDS]:
        cand = []
        for i, s in enumerate(S):
            if s["kind"] != kind:
                continue
            v = s["values"]
            sd = np.nanstd(v)
            if not np.isfinite(sd) or sd == 0:
                continue
            r = R[i] = runs(v)
            e = np.arange(W, len(v) - H + 1)
            ok = (r[e - 1] >= W) & (r[e + H - 1] >= H)
            cand += [(i, int(x)) for x in e[ok]]
        pick = rng.choice(len(cand), min(PER_KIND, len(cand)), replace=False)
        for j in pick:
            i, e = cand[j]
            v = S[i]["values"]
            z = (v - np.nanmean(v)) / np.nanstd(v)
            L = min(CTX, R[i][e - 1])
            x = np.full(CTX, np.nan, np.float32)
            x[CTX - L:] = z[e - L:e]
            X.append(x)
            Y.append(z[e:e + H].astype(np.float32))
            K.append(OLD_KIND[kind])
            I.append(i)
    X, Y, K, I = np.array(X), np.array(Y), np.array(K), np.array(I)
    order = rng.permutation(len(X))
    X, Y, K, I = X[order], Y[order], K[order], I[order]
    ntr = int(round(0.8 * len(X)))
    return dict(X_tr=X[:ntr], y_tr=Y[:ntr], kind_tr=K[:ntr], series_tr=I[:ntr], X_va=X[ntr:], y_va=Y[ntr:],
                kind_va=K[ntr:], series_va=I[ntr:])


def series_windows(v, h=H):
    """Every valid window of one series of the type-matched corpus, built as matched_window_split builds them."""
    sd = np.nanstd(v)
    if not np.isfinite(sd) or sd == 0:
        return np.empty((0, CTX), np.float32), np.empty((0, h), np.float32)
    r = runs(v)
    e = np.arange(W, len(v) - h + 1)
    e = e[(r[e - 1] >= W) & (r[e + h - 1] >= h)]
    z = (v - np.nanmean(v)) / sd
    X = np.full((len(e), CTX), np.nan, np.float32)
    Y = np.empty((len(e), h), np.float32)
    for k, t in enumerate(e):
        L = min(CTX, r[t - 1])
        X[k, CTX - L:] = z[t - L:t]
        Y[k] = z[t:t + h]
    return X, Y


# ── split by series ──────────────────────────────────────────────────────────────────────────────────────────────

def series_split(kind, series, seed=SPLIT_SEED, frac=0.2):
    """True for the windows of the validation series: round(frac * n) of the n series of each type, at random."""
    rng = np.random.default_rng(seed)
    val = set()
    # the types are visited in the alphabetical order of their original names (covid, heart_rate, ira, nacimientos,
    # urgencias), the order the random draws of the article followed
    for k in sorted(set(kind), key=lambda t: NEW_KIND.get(t, t)):
        ids = np.unique(series[kind == k])
        val |= set(rng.permutation(ids)[:int(round(frac * len(ids)))].tolist())
    return np.isin(series, list(val))


def load(path) -> dict:
    """All the arrays of a .npz file, as a dict."""
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def window_corpus(name: str) -> dict:
    """A window split with its Chronos-2 labels: X/y/kind/series/mu/d _tr/_va."""
    c = load(CORPORA / f"{name}_window.npz")
    lab = load(LABELS / f"{name}_window_chronos2.npz")
    for side, key in (("tr", "train"), ("va", "val")):
        c[f"mu_{side}"], c[f"d_{side}"] = lab[f"{key}_mu"], lab[f"{key}_d"]
    return c


def build_series_split(name: str) -> None:
    """The windows and labels of a window split, re-split by series (80/20 of the series of each type, seed 42)."""
    c = window_corpus(name)
    cat = {k: np.concatenate([c[f"{k}_tr"], c[f"{k}_va"]]) for k in ("X", "y", "kind", "series", "mu", "d")}
    if name == "general":
        cat["kind"] = cat["kind"].astype(str)
    va = series_split(cat["kind"], cat["series"])
    _save(SPLITS / f"{name}_series.npz", **{f"{k}_tr": v[~va] for k, v in cat.items()},
          **{f"{k}_va": v[va] for k, v in cat.items()})


# ── leave one type out ───────────────────────────────────────────────────────────────────────────────────────────

def build_loo(device=None) -> None:
    """The type-matched corpus without each type, with the total number of windows of the full corpus shared among the
    four remaining types (a quarter each, on both sides): the windows the full split already has, plus new ones drawn
    with seed 42 from the same series, labelled with Chronos-2."""
    from distloss.teachers import label_windows, load_chronos2
    z = load(SPLITS / "matched_series.npz")
    S = matched_series()
    n_side = {side: len(z[f"y_{side}"]) // (len(KINDS) - 1) for side in ("tr", "va")}
    rng = np.random.default_rng(SPLIT_SEED)
    pool = {}
    for side in ("tr", "va"):
        for k in KINDS:
            m = z[f"kind_{side}"] == k
            X0, y0, s0 = z[f"X_{side}"][m], z[f"y_{side}"][m], z[f"series_{side}"][m]
            have = {(int(si), x.tobytes(), y.tobytes()) for si, x, y in zip(s0, X0, y0, strict=True)}
            cand_X, cand_y, cand_s = [], [], []
            for si in np.unique(s0):
                Xs, ys = series_windows(np.asarray(S[int(si)]["values"], float))
                for x, y in zip(Xs, ys, strict=True):
                    if (int(si), x.tobytes(), y.tobytes()) not in have:
                        cand_X.append(x)
                        cand_y.append(y)
                        cand_s.append(si)
            need = max(n_side[side] - len(y0), 0)
            pick = rng.choice(len(cand_y), min(need, len(cand_y)), replace=False) if need else np.array([], int)
            new_X = np.array([cand_X[i] for i in pick], np.float32).reshape(-1, CTX)
            new_y = np.array([cand_y[i] for i in pick], np.float32).reshape(-1, H)
            new_s = np.array([cand_s[i] for i in pick], int)
            pool[(side, k)] = dict(X=np.concatenate([X0, new_X]), y=np.concatenate([y0, new_y]),
                                   series=np.concatenate([s0, new_s]), kind=np.array([k] * (len(y0) + len(new_y))),
                                   mu=z[f"mu_{side}"][m], d=z[f"d_{side}"][m], n_old=len(y0))
            print(f"  {side} {k}: {len(y0)} windows + {len(new_y)} new of {len(cand_y)} candidates", flush=True)
    model = load_chronos2(device)
    for p in pool.values():
        new = p["X"][p["n_old"]:]
        if len(new):
            mu, d = label_windows(model, new, H, verbose=False)
            p["mu"], p["d"] = np.concatenate([p["mu"], mu]), np.concatenate([p["d"], d])
    for out in KINDS:
        keep = [k for k in KINDS if k != out]
        arrs = {f"{f}_{side}": np.concatenate([pool[(side, k)][f] for k in keep])
                for side in ("tr", "va") for f in ("X", "y", "series", "kind", "mu", "d")}
        _save(SPLITS / f"loo_{out}.npz", **arrs)


# ── commands ─────────────────────────────────────────────────────────────────────────────────────────────────────

def label(args) -> None:
    """Chronos-2 labels of the window splits (train and validation separately, as for the article)."""
    from distloss.teachers import label_windows, load_chronos2
    what = ["general", "matched"] if "all" in args.what else args.what
    model = load_chronos2(args.device)
    for name in what:
        c = load(CORPORA / f"{name}_window.npz")
        out = {}
        for side, key in (("tr", "train"), ("va", "val")):
            out[f"{key}_mu"], out[f"{key}_d"] = label_windows(model, c[f"X_{side}"], H)
        path = LABELS / f"{name}_window_chronos2.npz"
        if getattr(args, "check", False) and path.exists():
            ref = load(path)
            diff = max(float(np.abs(out[k] - ref[k]).max()) for k in out)
            print(f"  {name}: largest difference with the cached labels {diff:.3g}")
        else:
            _save(path, **out)


def main(args) -> None:
    """Entry point of the command (see the module docstring)."""
    what = ["general", "matched", "series_split", "loo"] if "all" in args.what else args.what
    if "general" in what:
        _save(CORPORA / "general_window.npz", **general_window_split())
    if "matched" in what:
        _save(CORPORA / "matched_window.npz", **matched_window_split())
    if "series_split" in what:
        for name in ("matched", "general"):
            build_series_split(name)
    if "loo" in what:
        build_loo(getattr(args, "device", None))
