"""Idempotent downloads into data/raw/<source>/, with a SHA-256 check against the files the results came from.

    python -m distloss data download [--sources ins_covid rki_ari ...]
    python -m distloss data status

A file already on disk is not downloaded again. A file whose SHA-256 differs from the recorded one is kept and
reported: the source has changed since the article (live sources) and the numbers recomputed from it may differ.
"""

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import pandas as pd

from distloss.config import RAW_DIR
from distloss.data.sources import BY_KEY, SOURCES, File, Source

USER_AGENT = "distloss/1.0 (research code)"
VITALDB_PICK = Path(__file__).with_name("vitaldb_hr_pick.csv")


def sha256(path: Path) -> str:
    """SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _curl(url: str, params: dict | None, dest: Path) -> None:
    """Fallback for servers whose certificate chain Python's bundle cannot verify (some government portals):
    curl uses the operating system's certificate store (on Windows, Schannel)."""
    import subprocess
    import sys
    from urllib.parse import urlencode
    full = url + ("?" + urlencode(params) if params else "")
    cmd = ["curl", "-sSL", "--fail", "-A", USER_AGENT, "-o", str(dest), full]
    if sys.platform == "win32":
        cmd.insert(1, "--ssl-no-revoke")
    subprocess.run(cmd, check=True)


def _get(url: str, params: dict | None = None, stream: bool = False):
    import requests
    r = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=600, stream=stream)
    r.raise_for_status()
    return r


def _get_json(url: str, params: dict):
    import requests
    try:
        return _get(url, params).json()
    except requests.exceptions.SSLError:
        tmp = RAW_DIR / ".tmp_page.json"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        _curl(url, params, tmp)
        out = json.loads(tmp.read_text(encoding="utf-8"))
        tmp.unlink()
        return out


def fetch(url: str, dest: Path, params: dict | None = None) -> None:
    """Stream url to dest through a temporary file."""
    import requests
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    try:
        with _get(url, params, stream=True) as r, open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    except requests.exceptions.SSLError:
        _curl(url, params, tmp)
    tmp.replace(dest)


def check(source: Source, f: File) -> str:
    """'ok', 'missing', 'changed' (SHA-256 differs) or 'present' (no recorded SHA-256)."""
    p = RAW_DIR / source.key / f.name
    if not p.exists():
        return "missing"
    if f.sha256 is None:
        return "present"
    return "ok" if sha256(p) == f.sha256 else "changed"


def report(source: Source, f: File, state: str) -> None:
    """Print the state of one downloaded file."""
    msg = {"ok": "matches the file of the article",
           "present": "present (no recorded SHA-256)",
           "changed": "DIFFERS from the file of the article: the source has changed since "
                      f"{source.accessed}; results recomputed from it may not match the published ones",
           "missing": "missing"}[state]
    print(f"  {source.key}/{f.name}: {msg}")


# ── sources with their own protocol ──────────────────────────────────────────────────────────────────────────────

def _bidmc(source: Source) -> None:
    folder = RAW_DIR / source.key
    if all((folder / n).exists() for n in ("BIDMC32HR_TRAIN.ts", "BIDMC32HR_TEST.ts")):
        return
    z = folder / "BIDMC32HR.zip"
    if not z.exists():
        fetch(source.files[0].url, z)
    with zipfile.ZipFile(z) as zf:
        for member in zf.namelist():
            name = Path(member).name
            if name in ("BIDMC32HR_TRAIN.ts", "BIDMC32HR_TEST.ts"):
                with zf.open(member) as src, open(folder / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)


def _socrata_paged(source: Source) -> None:
    """HUS emergency visits: the JSON API in pages of 50 000 rows, saved as one CSV."""
    f = source.files[0]
    dest = RAW_DIR / source.key / f.name
    if dest.exists():
        return
    rows, offset, page = [], 0, 50000
    while True:
        chunk = _get_json(f.url, dict(f.params, **{"$limit": page, "$offset": offset}))
        rows += chunk
        if len(chunk) < page:
            break
        offset += page
    dest.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest, index=False)


def _vitaldb(source: Source) -> None:
    folder = RAW_DIR / source.key
    trks = folder / "trks.csv.gz"
    if not trks.exists():
        fetch(source.files[0].url, trks)
    pick = pd.read_csv(VITALDB_PICK)
    (folder / "hr").mkdir(parents=True, exist_ok=True)
    for r in pick.itertuples():
        dest = folder / "hr" / f"case_{r.caseid}.csv.gz"
        if not dest.exists():
            fetch(f"https://api.vitaldb.net/{r.tid}", dest)


SPECIAL = {"bidmc32hr": _bidmc, "hus_emergency": _socrata_paged, "vitaldb_hr": _vitaldb}


def download(source: Source, manual_ok: bool = False) -> bool:
    """Download one source; False if a manual step is missing."""
    if source.key in SPECIAL:
        SPECIAL[source.key](source)
    else:
        for f in source.files:
            dest = RAW_DIR / source.key / f.name
            if f.url is None:
                continue
            if not dest.exists():
                print(f"  downloading {source.key}/{f.name} ...", flush=True)
                fetch(f.url, dest, f.params)
    ok = True
    for f in source.files:
        if f.name == "BIDMC32HR.zip":
            continue
        state = check(source, f)
        report(source, f, state)
        if state == "missing":
            ok = False
    if not ok and source.manual:
        print(f"  {source.key}: {source.manual}")
        if not manual_ok:
            raise SystemExit(f"{source.key}: missing files (manual step above)")
    return ok


def main(sources=None, manual_ok: bool = False, level: int | None = None) -> None:
    """Entry point of the command (see the module docstring)."""
    todo = [BY_KEY[k] for k in sources] if sources else [s for s in SOURCES if level is None or s.level == level]
    for s in todo:
        download(s, manual_ok)


def status() -> None:
    """Report, for every file of every source, whether it is present and matches the article's."""
    for s in SOURCES:
        for f in s.files:
            if f.name != "BIDMC32HR.zip":
                report(s, f, check(s, f))


__all__ = ["main", "status", "sha256", "fetch"]
