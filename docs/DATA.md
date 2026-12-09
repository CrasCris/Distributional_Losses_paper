# Data

The repository does not ship data. Two commands download the sources and build what the experiments read:

```sh
python -m distloss data download      # every source -> data/raw/<key>/   (~3 GB; checked against SHA-256)
python -m distloss data prepare       # -> data/processed/
python -m distloss data status        # what is on disk and whether it matches the files of the article
```

`data download` fetches each source into `data/raw/<key>/` (a file already on disk is not fetched again) and checks it
against the SHA-256 of the file the results were computed from (`src/distloss/data/sources.py`). A file that differs is
kept and reported: live sources (INS, RKI, ERVISS, Eurostat, NYC Open Data) change over time, so a new download may not
give the same series. One source needs a **manual download**: the DANE births microdata (see the table below; save the
zip files in `data/raw/dane_births/` and run `data download` again). `--manual-ok` lets the other sources go on
without it.

`data prepare` builds:

- `data/processed/evaluation/<dataset>/<series>.csv`: the 121 series of the five healthcare datasets (COVID-19,
  heart rate, acute respiratory infections, births, emergency visits). Each series is compared with the article's
  (SHA-256 of its values, `src/distloss/data/processed_sha256.csv`);
- `data/processed/matched_series.pkl`: the 1,727 series of the type-matched distillation corpus, compared type by type
  with the article's (`src/distloss/data/matched_sha256.csv`).

The general distillation corpus is read directly from `data/raw/time300b/healthcare/` (the healthcare domain of
Time-300B). The corpora, their windows, splits and teacher labels are then built by `python -m distloss corpus` and
`python -m distloss label` (README.md).

`--sources` restricts either command to some sources (download: the keys of the table; prepare: `ins_covid`,
`bidmc32hr`, `rki_ari`, `dane_births`, `hus_emergency`, `matched`). The data paths can be moved with the environment
variable `DISTLOSS_DATA`.

## Sources

| key | source | used for | license | registration / terms | derived data redistributable? | access date of the results | processed by |
|---|---|---|---|---|---|---|---|
| `ins_covid` | Instituto Nacional de Salud, *Casos positivos de COVID-19 en Colombia*, datos.gov.co `gt2j-8ykr` (1.2 GB line list) | evaluation: COVID-19, 8 daily series by date of symptom onset | CC BY-SA 4.0 | no | yes, under CC BY-SA 4.0 | snapshot of 2024-01-17 (live) | `data/prepare.py: prepare_covid` |
| `bidmc32hr` | BIDMC32HR, Monash/UEA/UCR TSER archive (timeseriesclassification.com; Zenodo 18485047), from PhysioNet *BIDMC PPG and Respiration* | evaluation: heart rate, 53 patients | CC BY 4.0; BIDMC: ODC-By 1.0 | no | yes, with attribution | 2024-01-09 | `prepare_heart_rate` |
| `rki_ari` | Robert Koch-Institut, *ARE-Konsultationsinzidenz* (GitHub; Zenodo 10.5281/zenodo.23387357) | evaluation: acute respiratory infections, 22 series | CC BY 4.0 | no | yes, with attribution | 2026-10-18 (live; weeks up to 2026-W37 kept) | `prepare_ari` |
| `dane_births` | DANE, *Estadísticas Vitales*, births microdata 1998–2024 (ANDA catalogue, https://microdatos.dane.gov.co) | evaluation: births, Colombia and 33 departments | no explicit license; public microdata, DANE must be cited; statistical use | **manual download** after accepting the portal's terms | **not redistributed** (unclear) | 2025 | `prepare_births` |
| `hus_emergency` | E.S.E. Hospital Universitario de Santander, *Consultas urgentes*, datos.gov.co `cqrx-n6m4` | evaluation: emergency visits, 4 daily series | CC BY-SA 4.0 | no | yes, under CC BY-SA 4.0 | Jan 2024 – Nov 2025 (re-downloaded 2026-11-13: identical) | `prepare_emergency` |
| `time300b` | Time-300B, healthcare domain (Hugging Face `Maple728/Time-300B`) | general distillation corpus | Apache-2.0 | no | yes | 2025 | `data/corpora.py` |
| `jhu_covid` | JHU CSSE COVID-19 Data Repository (archived 2023) | type-matched corpus: COVID-19 | CC BY 4.0 | no | yes, with attribution | 2026-11-09 | `prepare_matched` |
| `vitaldb_hr` | VitalDB open dataset, Solar8000/HR of 200 cases (`src/distloss/data/vitaldb_hr_pick.csv`) | type-matched corpus: heart rate | CC BY 4.0 under the VitalDB data use agreement (no re-identification) | users should read and accept the DUA | yes, under CC BY 4.0 | 2026-11-09 | `prepare_matched` |
| `ecdc_erviss` | ECDC / WHO Europe, ERVISS ILI and ARI rates (GitHub `EU-ECDC/Respiratory_viruses_weekly_data`) | type-matched corpus: respiratory infections (Germany excluded) | repository EUPL-1.2; ECDC reuse policy | no | yes, with attribution (to confirm) | 2026-11-09 (live) | `prepare_matched` |
| `eurostat_births` | Eurostat `demo_fmonth` | type-matched corpus: births | Eurostat reuse policy (free reuse with attribution) | no | yes (to confirm) | 2026-11-09 (live) | `prepare_matched` |
| `sursaud` | Santé publique France, SurSaUD / OSCOUR emergency visits by department (data.gouv.fr, file of 2025-01-01) | type-matched corpus: emergency visits (France) | Licence Ouverte 2.0 | no | yes | 2026-11-09 | `prepare_matched` |
| `nyc_ed` | NYC DOHMH, ED visits by modified ZCTA, NYC Open Data `2nwg-uqyg` (extract of 2022-12-05) | type-matched corpus: emergency visits (New York City) | NYC Open Data terms of use; no explicit dataset license found | no | **unclear** | 2026-11-09 | `prepare_matched` |

## Fixed points of the data (seeds and cut-offs)

- COVID-19: counts from 2020-02-27 to 60 days before the snapshot of 2024-01-17 (reporting delays).
- Respiratory infections: weeks up to 2026-W37 (four weeks before the download, still being completed).
- Emergency visits: November 2024 is set as missing; weekend visits were registered on the next working day.
- Heart rate: patients are separated at jumps above 5 bpm and in blocks of 150 cases; series shorter than 60 are dropped.
- Births: monthly counts by department of occurrence, 1998-01 to 2024-12.
- Type-matched corpus:
  - JHU from 2020-03-01 to 2021-12-31, series with more than 20,000 cases and less than 15 % zeros, Colombia
    excluded;
  - ERVISS without Germany;
  - VitalDB stretches without gaps above 10 s, resampled to 3 s.
- The seeds are listed in [SEEDS.md](SEEDS.md).
