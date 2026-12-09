"""From data/raw/ to data/processed/: the evaluation series and the series of the type-matched corpus.

    python -m distloss data prepare [--sources ...]

Evaluation series: data/processed/evaluation/<dataset>/<unit>.csv (columns date, value; heart rate: t, value).
Type-matched corpus: data/processed/matched_series.pkl, a list of dict(kind, source, name, freq, values).
The processing is that of the original repository, unchanged; ``verify`` compares the result with the SHA-256 of the
series the article was computed from (distloss/data/processed_sha256.csv).
"""

import hashlib
import io
import os
import pickle
import tempfile
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from distloss.config import PROCESSED_DIR, RAW_DIR

EVAL_DIR = PROCESSED_DIR / "evaluation"
MATCHED_SERIES = PROCESSED_DIR / "matched_series.pkl"
SHA_FILE = Path(__file__).with_name("processed_sha256.csv")
MATCHED_SHA_FILE = Path(__file__).with_name("matched_sha256.csv")


def _write(df: pd.DataFrame, dataset: str, unit: str) -> None:
    out = EVAL_DIR / dataset
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{unit}.csv", index=False, lineterminator="\n")


# ── COVID-19 (INS line list) ─────────────────────────────────────────────────────────────────────────────────────
#: unit -> filter by department (True) or by municipality (False); this order is the order of the evaluation
COVID_UNITS = {"CALI": False, "BOGOTA": False, "MEDELLIN": False, "SANTANDER": True, "ANTIOQUIA": True, "VALLE": True,
               "BOYACA": True, "CUNDINAMARCA": True}
COVID_SNAPSHOT = pd.Timestamp("2024-01-17")       # last "fecha reporte web" of the file used
COVID_CENSOR_DAYS = 60                            # recent weeks are incomplete (reporting delay)
COVID_END = COVID_SNAPSHOT - pd.Timedelta(days=COVID_CENSOR_DAYS)


def covid_counts(raw: pd.DataFrame, dep: bool, name: str) -> pd.Series:
    """Daily counts by date of symptom onset for one unit over 2020-02-27 .. 2024-01-15, missing days = 0."""
    d = raw.copy()
    d.columns = d.columns.str.strip().str.lower().str.replace(" ", "_")
    d["fecha_de_inicio"] = pd.to_datetime(d["fecha_de_inicio_de_síntomas"], errors="coerce")
    d = d.dropna(subset=["fecha_de_inicio"])
    col = "nombre_departamento" if dep else "nombre_municipio"
    mask = d[col].str.strip().str.upper() == name
    cases = d.loc[mask, "fecha_de_inicio"].value_counts().rename_axis("fecha").reset_index(name="frecuencia")
    days = pd.DataFrame({"fecha": pd.date_range("2020-02-27", "2024-01-15", freq="D")})
    df = days.merge(cases, on="fecha", how="left")
    return pd.Series(df["frecuencia"].fillna(0).astype(int).to_numpy(float), index=df["fecha"])


def prepare_covid() -> None:
    """The eight daily COVID-19 series from the INS line list."""
    raw = pd.read_csv(RAW_DIR / "ins_covid" / "covid_19.csv", low_memory=False,
                      usecols=["Nombre departamento", "Nombre municipio", "Fecha de inicio de síntomas"])
    for unit, dep in COVID_UNITS.items():
        s = covid_counts(raw, dep, unit)
        s = s[s.index <= COVID_END]
        _write(pd.DataFrame({"date": s.index.strftime("%Y-%m-%d"), "value": s.to_numpy()}), "covid", unit)


# ── heart rate (BIDMC32HR) ───────────────────────────────────────────────────────────────────────────────────────
HR_JUMP_BPM, HR_BLOCK, HR_STEP_SEC, HR_MIN_LEN = 5.0, 150, 3.0, 60


def hr_labels(path: Path) -> np.ndarray:
    """The trailing heart-rate label of every case of a .ts file (the PPG/ECG values are skipped)."""
    labels, in_data = [], False
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not in_data:
                in_data = line.strip().lower() == "@data"
                continue
            line = line.strip()
            if line:
                labels.append(float(line.rsplit(":", 1)[-1]))
    return np.asarray(labels, dtype=float)


def hr_patients(labels: np.ndarray) -> list:
    """Per-patient runs: split at jumps above 5 bpm; runs that are an exact multiple of 150 cases are split in
    blocks of 150 (adjacent patients whose rates happened to match); runs shorter than 60 are dropped."""
    jump = np.where(np.abs(np.diff(labels)) > HR_JUMP_BPM)[0]
    bounds = [0] + [i + 1 for i in jump] + [len(labels)]
    out = []
    for run in (labels[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)):
        n = len(run)
        if n >= 2 * HR_BLOCK and n % HR_BLOCK == 0:
            out.extend(run[i:i + HR_BLOCK] for i in range(0, n, HR_BLOCK))
        else:
            out.append(run)
    return [p for p in out if len(p) >= HR_MIN_LEN]


def prepare_heart_rate() -> None:
    """The 53 heart-rate series of BIDMC32HR (one per patient)."""
    series = []
    for fn in ("BIDMC32HR_TRAIN.ts", "BIDMC32HR_TEST.ts"):
        series += hr_patients(hr_labels(RAW_DIR / "bidmc32hr" / fn))
    for idx, s in enumerate(series):
        _write(pd.DataFrame({"t": np.arange(len(s)) * HR_STEP_SEC, "value": s}), "heart_rate", f"heart_rate_{idx:03d}")


# ── acute respiratory infections (RKI) ───────────────────────────────────────────────────────────────────────────
ARI_END_WEEK = "2026-W37"          # four weeks before the last week of the download (2026-10-18): late reports
ARI_AGES = {"00+": "alemania_total", "0-4": "alemania_0_4", "5-14": "alemania_5_14", "15-34": "alemania_15_34",
            "35-59": "alemania_35_59", "60+": "alemania_60"}


def _monday(week: str) -> pd.Timestamp:
    y, w = week.split("-W")
    return pd.Timestamp.fromisocalendar(int(y), int(w), 1)


def prepare_ari() -> None:
    """The 22 weekly series of acute respiratory infections of the RKI."""
    d = pd.read_csv(RAW_DIR / "rki_ari" / "ARE-Konsultationsinzidenz.tsv", sep="\t")
    d["date"] = d.Kalenderwoche.map(_monday)
    d = d[d.date <= _monday(ARI_END_WEEK)]
    keep = {}
    for (state, age), x in d.groupby(["Bundesland", "Altersgruppe"]):
        if state == "Bundesweit" and age in ARI_AGES:
            keep[ARI_AGES[age]] = x
        elif state != "Bundesweit" and age == "00+":
            keep[state.lower().replace("-", "_")] = x
    for unit, x in sorted(keep.items()):
        x = x.sort_values("date")
        if not (x.date.diff().dropna() == pd.Timedelta(days=7)).all():
            raise RuntimeError(f"{unit}: the weeks are not consecutive")
        if x.ARE_Konsultationsinzidenz.isna().any():
            raise RuntimeError(f"{unit}: missing values")
        _write(pd.DataFrame({"date": x.date.dt.strftime("%Y-%m-%d"), "value": x.ARE_Konsultationsinzidenz.astype(float)}),
               "ari", unit)


# ── births (DANE microdata) ──────────────────────────────────────────────────────────────────────────────────────
DEPARTMENTS = {5: "antioquia", 8: "atlantico", 11: "bogota", 13: "bolivar", 15: "boyaca", 17: "caldas", 18: "caqueta",
               19: "cauca", 20: "cesar", 23: "cordoba", 25: "cundinamarca", 27: "choco", 41: "huila", 44: "la_guajira",
               47: "magdalena", 50: "meta", 52: "narino", 54: "norte_santander", 63: "quindio", 66: "risaralda",
               68: "santander", 70: "sucre", 73: "tolima", 76: "valle", 81: "arauca", 85: "casanare", 86: "putumayo",
               88: "san_andres", 91: "amazonas", 94: "guainia", 95: "guaviare", 97: "vaupes", 99: "vichada"}


def _pick(cols, want):
    return {c.lower().strip().strip('"'): c for c in cols}[want]


def _read_births_table(raw: bytes, name: str) -> pd.DataFrame:
    """Year, month and department of occurrence of every birth of one table (txt, csv or SPSS .sav)."""
    low = name.lower()
    if low.endswith(".sav"):
        import pyreadstat
        with tempfile.NamedTemporaryFile(suffix=".sav", delete=False) as tmp:
            tmp.write(raw)
            path = tmp.name
        try:
            _, meta = pyreadstat.read_sav(path, metadataonly=True)
            cols = [_pick(meta.column_names, k) for k in ("ano", "mes", "cod_dpto")]
            df, _ = pyreadstat.read_sav(path, usecols=cols)
        finally:
            os.remove(path)
    else:
        sep = "\t" if low.endswith(".txt") else ","
        head = pd.read_csv(io.BytesIO(raw), sep=sep, nrows=0, encoding="latin-1")
        cols = [_pick(head.columns, k) for k in ("ano", "mes", "cod_dpto")]
        df = pd.read_csv(io.BytesIO(raw), sep=sep, usecols=cols, encoding="latin-1", dtype=str, low_memory=False)
    df.columns = [c.lower().strip().strip('"') for c in df.columns]
    return pd.DataFrame({k: pd.to_numeric(df[c], errors="coerce") for k, c in (("ano", "ano"), ("mes", "mes"),
                                                                              ("dpto", "cod_dpto"))})


def _births_tables(zf: zipfile.ZipFile):
    """(name, bytes) of the births table of every year in a zip (csv/txt preferred over .sav; nested zips)."""
    names = [n for n in zf.namelist() if not n.endswith("/")]
    for n in names:
        if n.lower().endswith(".zip"):
            yield from _births_tables(zipfile.ZipFile(io.BytesIO(zf.read(n))))
    text = [n for n in names if n.lower().endswith((".csv", ".txt"))]
    sav = [n for n in names if n.lower().endswith(".sav")]
    for n in text or sav:
        yield n, zf.read(n)


def prepare_births() -> None:
    """The 34 monthly births series (Colombia and its departments) from the DANE microdata."""
    counts = []
    for fn in sorted(os.listdir(RAW_DIR / "dane_births")):
        if fn.endswith(".zip"):
            for name, raw in _births_tables(zipfile.ZipFile(RAW_DIR / "dane_births" / fn)):
                t = _read_births_table(raw, name)
                counts.append(t.dropna().astype(int).groupby(["ano", "mes", "dpto"]).size().rename("n").reset_index())
    c = pd.concat(counts).groupby(["ano", "mes", "dpto"]).n.sum().reset_index()
    c = c[(c.ano >= 1998) & (c.ano <= 2024) & (c.mes.between(1, 12))]
    idx = pd.period_range("1998-01", "2024-12", freq="M")
    c["period"] = pd.PeriodIndex([pd.Period(year=y, month=m, freq="M") for y, m in zip(c.ano, c.mes, strict=True)])
    series = {"colombia": c.groupby("period").n.sum().reindex(idx, fill_value=0)}
    for code, name in DEPARTMENTS.items():
        series[name] = c[c.dpto == code].groupby("period").n.sum().reindex(idx, fill_value=0)
    for unit, s in series.items():
        _write(pd.DataFrame({"date": s.index.to_timestamp().strftime("%Y-%m-%d"), "value": s.values}), "births", unit)


# ── emergency visits (HUS) ───────────────────────────────────────────────────────────────────────────────────────
MONTHS = {"ENERO": 1, "FEBRERO": 2, "MARZO": 3, "ABRIL": 4, "MAYO": 5, "JUNIO": 6, "JULIO": 7, "AGOSTO": 8,
          "SEPTIEMBRE": 9, "SETIEMBRE": 9, "OCTUBRE": 10, "NOVIEMBRE": 11, "DICIEMBRE": 12}
MIN_PER_DAY = 5.0
#: November 2024: weekend consultations were registered on the next working day; the month is left missing
EMERGENCY_MISSING = ("2024-11-01", "2024-11-30")


def _slug(s) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()
    return "_".join(s.replace("(", " ").replace(")", " ").split())


def prepare_emergency() -> None:
    """The four daily series of emergency visits of the HUS."""
    df = pd.read_csv(RAW_DIR / "hus_emergency" / "consultas.csv", dtype=str)
    mon = df.mes_de_la_consulta.str.strip().str.upper()
    df["month"] = mon.map(MONTHS).fillna(pd.to_numeric(mon, errors="coerce"))
    df["date"] = pd.to_datetime(dict(year=pd.to_numeric(df.ano_de_la_consulta, errors="coerce"), month=df.month,
                                     day=pd.to_numeric(df.dia_de_la_consulta, errors="coerce")), errors="coerce")
    df = df.dropna(subset=["date"])
    idx = pd.date_range(df.date.min(), df.date.max(), freq="D")
    series = {"total": df.groupby("date").size().reindex(idx, fill_value=0)}
    for grp, g in df.groupby(df.ciclo_de_vida.fillna("sin dato")):
        s = g.groupby("date").size().reindex(idx, fill_value=0)
        if s.mean() >= MIN_PER_DAY:
            series[_slug(grp)] = s
    for unit, s in series.items():
        s = s.astype(float)
        s.loc[EMERGENCY_MISSING[0]:EMERGENCY_MISSING[1]] = float("nan")
        _write(pd.DataFrame({"date": s.index.strftime("%Y-%m-%d"), "value": s.values}), "emergency", unit)


# ── the type-matched corpus (recovered from the scratch script of 2026-11-09 that built it) ─────────────────────

def _add(series, kind, source, name, freq, v):
    v = np.asarray(v, dtype=np.float64)
    ok = np.flatnonzero(np.isfinite(v))
    if len(ok):
        series.append(dict(kind=kind, source=source, name=name, freq=freq, values=v[ok[0]:ok[-1] + 1]))


def _jhu(path):
    j = pd.read_csv(path)
    dcols = [c for c in j.columns if c.count("/") == 2]
    return j, dcols, pd.to_datetime(dcols, format="%m/%d/%y")


def build_matched_series() -> list:
    """The series of the five types, in the order and with the selections of the article's corpus."""
    S = []
    # births: monthly live births of European countries (Eurostat demo_fmonth)
    t = pd.read_csv(RAW_DIR / "eurostat_births" / "demo_fmonth.tsv", sep="\t", dtype=str)
    key = t.columns[0]
    t[["freq", "unit", "month", "geo"]] = t[key].str.split(",", expand=True)
    t = t[t.month.str.match(r"^M\d\d$") & (t.geo.str.len() == 2)]
    years = [c for c in t.columns if c.strip().isdigit()]
    long = t.melt(id_vars=["geo", "month"], value_vars=years, var_name="year", value_name="v")
    long["v"] = pd.to_numeric(long.v.str.replace(r"[^0-9.]", "", regex=True), errors="coerce")
    long["date"] = pd.to_datetime(long.year.str.strip() + "-" + long.month.str[1:] + "-01")
    for geo, g in long.groupby("geo"):
        _add(S, "nacimientos", "Eurostat demo_fmonth", f"births {geo}", "monthly",
             g.set_index("date").v.sort_index().asfreq("MS").to_numpy())
    # emergency visits: France (SurSaUD, by department and age class) and New York City (by ZCTA)
    d = pd.read_csv(RAW_DIR / "sursaud" / "sursaud_dep.csv", sep=";", dtype={"dep": str, "sursaud_cl_age_corona": str})
    d["date"] = pd.to_datetime(d.date_de_passage)
    for (dep, age), g in d.groupby(["dep", "sursaud_cl_age_corona"]):
        _add(S, "urgencias", "SurSaUD (France)", f"ED visits dep {dep} age {age}", "daily",
             g.set_index("date").nbre_pass_tot.sort_index().asfreq("D").to_numpy())
    n = pd.read_csv(RAW_DIR / "nyc_ed" / "nyc_last.csv", dtype={"mod_zcta": str})
    n["date"] = pd.to_datetime(n.date)
    for z, g in n.groupby("mod_zcta"):
        _add(S, "urgencias", "NYC DOHMH", f"ED visits ZCTA {z}", "daily",
             g.set_index("date").total_ed_visits.sort_index().asfreq("D").to_numpy())
    # COVID-19: daily new cases of countries and US states (JHU CSSE), Colombia excluded, 2020-03 .. 2021-12
    for fn, col, src in (("confirmed_global.csv", "Country/Region", "JHU CSSE global"),
                         ("confirmed_US.csv", "Province_State", "JHU CSSE US")):
        j, dcols, dates = _jhu(RAW_DIR / "jhu_covid" / fn)
        g = j.groupby([col])[dcols].sum()
        keep = (dates >= "2020-03-01") & (dates <= "2021-12-31")
        for name, row in g.iterrows():
            if src.endswith("global") and name == "Colombia":
                continue
            new = np.clip(np.diff(row.to_numpy(float)), 0, None)[keep[1:]]
            if new.sum() > 20000 and (new == 0).mean() < 0.15:
                _add(S, "covid", src, f"COVID cases {name}", "daily", new)
    # respiratory infections: weekly ARI / ILI rates (ECDC ERVISS), Germany excluded (its ARI is the RKI series)
    e = pd.read_csv(RAW_DIR / "ecdc_erviss" / "ILIARIRates.csv")
    e = e[e.countryname != "Germany"]
    e["date"] = pd.to_datetime(e.yearweek + "-1", format="%G-W%V-%u")
    for (c, ind, age), g in e.groupby(["countryname", "indicator", "age"]):
        _add(S, "ira", "ECDC ERVISS", f"{ind} {c} {age}", "weekly",
             g.groupby("date").value.mean().sort_index().asfreq("7D").to_numpy())
    # heart rate: VitalDB Solar8000/HR of the 200 cases, contiguous stretches (no gap above 10 s) on a 3-s grid
    hr_dir = RAW_DIR / "vitaldb_hr" / "hr"
    for f in sorted(os.listdir(hr_dir)):
        h = pd.read_csv(hr_dir / f, compression="gzip").dropna()
        h.columns = ["t", "hr"]
        h = h[(h.hr >= 20) & (h.hr <= 250)]
        if len(h) < 300:
            continue
        cut = np.flatnonzero(np.diff(h.t.to_numpy()) > 10) + 1
        for k, part in enumerate(np.split(h, cut)):
            if part.t.iloc[-1] - part.t.iloc[0] < 3 * 150:
                continue
            grid = np.arange(part.t.iloc[0], part.t.iloc[-1], 3.0)
            _add(S, "heart_rate", "VitalDB", f"HR {f.split('.')[0]} part {k}", "3 s", np.interp(grid, part.t, part.hr))
    return S


def matched_hashes(S: list) -> pd.DataFrame:
    """Per type of the matched corpus: the number of series and a SHA-256 of their names and values (float64)."""
    rows = []
    for kind in sorted({s["kind"] for s in S}):
        h = hashlib.sha256()
        part = [s for s in S if s["kind"] == kind]
        for s in part:
            h.update(s["name"].encode())
            h.update(np.ascontiguousarray(s["values"], dtype=np.float64).tobytes())
        rows.append(dict(kind=kind, n_series=len(part), sha256=h.hexdigest()))
    return pd.DataFrame(rows)


def verify_matched(S: list) -> None:
    """Compare the series of each type of the matched corpus with those of the article (src/distloss/data/
    matched_sha256.csv). Live sources (ERVISS, Eurostat, NYC) may have changed since 2026-11-09."""
    ref = pd.read_csv(MATCHED_SHA_FILE).set_index("kind")
    new = matched_hashes(S).set_index("kind")
    for kind, r in ref.iterrows():
        if kind not in new.index:
            print(f"  matched corpus {kind:12s} MISSING")
            continue
        q = new.loc[kind]
        state = "identical to the article's" if q.sha256 == r.sha256 else (
            f"DIFFERENT from the article's ({q.n_series} series, the article had {r.n_series})")
        print(f"  matched corpus {kind:12s} {state}")


def prepare_matched() -> None:
    """Build and save the series of the type-matched corpus, and compare them with the article's."""
    S = build_matched_series()
    MATCHED_SERIES.parent.mkdir(parents=True, exist_ok=True)
    with open(MATCHED_SERIES, "wb") as fh:
        pickle.dump(S, fh)
    print(f"  wrote {MATCHED_SERIES}: {len(S)} series")
    verify_matched(S)


STEPS = {"ins_covid": prepare_covid, "bidmc32hr": prepare_heart_rate, "rki_ari": prepare_ari,
         "dane_births": prepare_births, "hus_emergency": prepare_emergency, "matched": prepare_matched}
EVALUATION = ["ins_covid", "bidmc32hr", "rki_ari", "dane_births", "hus_emergency"]


# ── verification against the series of the article ─────────────────────────────────────────────────────────────

def series_hash(values: np.ndarray) -> str:
    """SHA-256 of a series' values as float64 (NaN included), independent of the CSV formatting."""
    return hashlib.sha256(np.ascontiguousarray(values, dtype=np.float64).tobytes()).hexdigest()


def verify() -> pd.DataFrame:
    """Compare every processed evaluation series with the one the article used (by value)."""
    ref = pd.read_csv(SHA_FILE)
    rows = []
    for r in ref.itertuples():
        p = EVAL_DIR / r.dataset / f"{r.unit}.csv"
        state = "missing" if not p.exists() else (
            "ok" if series_hash(pd.read_csv(p).value.to_numpy(float)) == r.sha256 else "DIFFERENT")
        rows.append(dict(dataset=r.dataset, unit=r.unit, state=state))
    out = pd.DataFrame(rows)
    for ds, g in out.groupby("dataset", sort=False):
        print(f"  {ds:12s} {(g.state == 'ok').sum():3d}/{len(g)} series identical to the article's"
              + ("" if (g.state == "ok").all() else f"  ({', '.join(sorted(set(g.state) - {'ok'}))})"))
    return out


def main(sources=None) -> None:
    """Entry point of the command (see the module docstring); by default every step."""
    for key in sources or EVALUATION + ["matched"]:
        print(f"  preparing {key} ...", flush=True)
        STEPS[key]()
    if not sources or set(sources) & set(EVALUATION):
        verify()
