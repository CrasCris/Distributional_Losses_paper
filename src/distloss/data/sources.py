"""Every data source of the article: where it is downloaded from, what the file was when the results were produced
(SHA-256), its license, and what it is used for. docs/DATA.md is the readable version.

A download that does not match its SHA-256 is kept but reported: live sources (INS, RKI, ERVISS, Eurostat, NYC Open
Data) change over time, and a new download may not give the same series.
"""

from dataclasses import dataclass, field


@dataclass
class File:
    """One downloadable file of a source."""

    name: str                    # path under data/raw/<source>/
    url: str | None              # None: manual download (see Source.manual)
    sha256: str | None           # of the file used for the article (None: not kept by the authors)
    params: dict | None = None   # query parameters (paged APIs)


@dataclass
class Source:
    """A data source: its files, license and what it is used for."""

    key: str
    title: str
    used_for: str
    license: str
    redistribution: str          # can derived data be redistributed (decision of the authors, docs/DATA.md)
    accessed: str                # date of the download the results come from
    level: int                   # 2: evaluation data; 3: distillation corpora
    files: list = field(default_factory=list)
    manual: str = ""             # instructions when a file cannot be downloaded automatically
    live: bool = False           # the source is updated: a new download may differ


SOURCES = [
    # ── evaluation data ───────────────────────────────────────────────────────────────────────────────────────
    Source("ins_covid", "Casos positivos de COVID-19 en Colombia (Instituto Nacional de Salud), datos.gov.co gt2j-8ykr",
           "evaluation: COVID-19 (8 series)", "CC BY-SA 4.0 (datos.gov.co)", "yes, under CC BY-SA 4.0",
           "2024-01-17 (last 'fecha reporte web' of the file)", 2,
           [File("covid_19.csv", "https://www.datos.gov.co/api/views/gt2j-8ykr/rows.csv?accessType=DOWNLOAD",
                 "bbdb32bfcf17b05a5173daf62457773f10862008384da662968d648c273992ab")], live=True),
    Source("bidmc32hr", "BIDMC32HR, Monash/UEA/UCR time-series extrinsic regression archive (from PhysioNet BIDMC)",
           "evaluation: heart rate (53 series)", "CC BY 4.0 (Zenodo 18485047); BIDMC: ODC-By 1.0",
           "yes, with attribution", "2024-01-09", 2,
           [File("BIDMC32HR.zip", "https://www.timeseriesclassification.com/aeon-toolkit/BIDMC32HR.zip", None),
            File("BIDMC32HR_TRAIN.ts", None, "096357784d839b30715eb9320d4f9487105e03b20f155586b9eab0f92d5552f3"),
            File("BIDMC32HR_TEST.ts", None, "ce4d9aef0c62b9e2c6a99f2f0218a870955072f0027f817b607b8fe806f5e7ad")],
           manual="the two .ts files are extracted from BIDMC32HR.zip"),
    Source("rki_ari", "ARE-Konsultationsinzidenz, Robert Koch-Institut (GitHub; Zenodo 10.5281/zenodo.23387357)",
           "evaluation: acute respiratory infections (22 series)", "CC BY 4.0", "yes, with attribution",
           "2026-10-18", 2,
           [File("ARE-Konsultationsinzidenz.tsv", "https://raw.githubusercontent.com/robert-koch-institut/"
                 "ARE-Konsultationsinzidenz/main/ARE-Konsultationsinzidenz.tsv",
                 "2b792528f38f6c0983ec342fbf8265cc6ba9b62db8a869c7eebb205a7ab34994")], live=True),
    Source("dane_births", "Estadísticas Vitales, nacimientos 1998-2024, microdatos DANE (ANDA)",
           "evaluation: births (34 series)", "no explicit license; free public microdata, cite DANE",
           "not redistributed (unclear)", "2025 (files of the ANDA catalogue)", 2,
           [File(n, None, h) for n, h in [
               ("nac_1998.zip", "f33a8b9eea7573bb45c686306ed868b6b3ba2e023be475e20f6fb29f16c44a19"),
               ("nac_1999.zip", "cc87820fb97315d04edb680afa67cf94013b905ae212435fc42e5d4b395c5495"),
               ("nac_2000.zip", "fabbf515707bf2d5182b3f012e7ae7bd5166c4e6c9a36da0993843b2e2b55251"),
               ("nac_2001.zip", "59077dd5254572a852ff97f6b10b57b779295fb29f12962cd9189e209d8565f6"),
               ("nac_2002.zip", "2466b78de9713f4b42aa32edfe3327c68d2f65daaa4fc998c954f37965bb4f0f"),
               ("nac_2003.zip", "96727e39b137b8e01d3ae16cfd244bc863fd65df63c82990b294b5b71fdabb61"),
               ("nac_2004.zip", "8e271df8459adeb3767d0d58639ba035d9bf933bb8777d94dd35ae241daf3eb3"),
               ("nac_2005.zip", "cff18f23753d9ce53a8bfe7ae0fc678b638e470783d53b01e74ffc3eefcf1bf6"),
               ("nac_2006.zip", "92077d39a1499d360b6607fa2c0b9d1c1157e825d78b9a6b71ec8c628d52237b"),
               ("nac_2007.zip", "a86e0a68c7de84e18914a797d9b6935e7e088358049fb736abcbae984feec31b"),
               ("nac_2008-2011.zip", "b6af620fdd501cee8618114f1f0a6f779944a705de0a1eb66081c86bfe888b93"),
               ("nac_2012-2013.zip", "d51cebe3dde2915489b10ae260bba4a842ad82e90dd091416dc9e335a349ada3"),
               ("nac_2014.zip", "e0cfb573d50451bca16eed7268d1495400c0829deb6cb611a9673f1796532b92"),
               ("nac_2015.zip", "31373cd31f3205c246347f212dc2c089dce81e398f16d751597373046767ab9a"),
               ("nac_2016.zip", "ec806ca477bf671008db7693c6f7df9b7ad81450511a326344d90131783055a8"),
               ("nac_2017-2018.zip", "9e739653b83512bf04f21af08bc9d3f04c06ee2f6abe4a3c5ec50037135aec77"),
               ("nac_2019.zip", "ec26f89f25489f19fb353f0e4e9025ec9e7516447c3568ff6d76de1241a70037"),
               ("nac_2020.zip", "baa6532d7c7017b1754273874304f0518e6b718dcc77729b8ffd166a7402f1d1"),
               ("nac_2021.zip", "2a5e1222daed3cd4aaee2bca529c0c17275c30134b09fc5c7a8656d1d1b8c0d4"),
               ("nac_2022.zip", "c6ca0d6e20fbb8fa9cfbfb3185e50549b1454fd3b4cfffb1d6f4ec381db3e507"),
               ("nac_2023.zip", "a7c60978bf515ee604fa36457f2c19e9306d364ab88fb408ba76bbf756dd289c"),
               ("nac_2024.zip", "b98fcffe3c820a2d35c48d2dc2ecaa36b4b34749f4d8f92a46b6f0a4fd4721ce")]],
           manual="Manual download (the ANDA portal serves the files after accepting its terms of use): at "
                  "https://microdatos.dane.gov.co, catalogue 'Estadísticas Vitales - EEVV', download the births "
                  "('nacimientos') microdata of every year 1998-2024 and save each archive in data/raw/dane_births/ "
                  "with the names listed in docs/DATA.md (one zip per year or per group of years, as published)."),
    Source("hus_emergency", "Consultas urgentes realizadas en la E.S.E. Hospital Universitario de Santander, "
           "datos.gov.co cqrx-n6m4", "evaluation: emergency visits (4 series)", "CC BY-SA 4.0 (datos.gov.co)",
           "yes, under CC BY-SA 4.0", "2025-12 (Jan 2024 - Nov 2025)", 2,
           [File("consultas.csv", "https://www.datos.gov.co/resource/cqrx-n6m4.json", None,
                 {"$select": "dia_de_la_consulta,mes_de_la_consulta,ano_de_la_consulta,ciclo_de_vida",
                  "$order": ":id"})]),
    # ── distillation corpora ──────────────────────────────────────────────────────────────────────────────────
    Source("time300b", "Time-300B, healthcare domain (Hugging Face Maple728/Time-300B)",
           "general distillation corpus", "Apache-2.0", "yes", "2025", 3,
           [File(f"healthcare/{d}/{f}", f"https://huggingface.co/datasets/Maple728/Time-300B/resolve/main/healthcare/"
                 f"{d}/{f}", h) for d, f, h in [
               ("cdc_fluview_ilinet", "data-1-of-1.bin", "2d91308767837901425d7d3d3b2e2f92c5b8148acbe175d279206a76dfa4e49e"),
               ("cdc_fluview_ilinet", "meta.json", "4a18833a33a400dd35a47454f567bc7daa08cea4f3637f3a395c23bc03b06b9b"),
               ("cdc_fluview_who_nrevss", "data-1-of-1.bin",
                "069b62b25ebdfb915ca4717888ea54384e55238c500c8a4f2de296810ae12a29"),
               ("cdc_fluview_who_nrevss", "meta.json", "d6328241fdab191eb957217b8b6b30f4252f25c640180f25667b7a891de7670f"),
               ("covid_deaths", "data-1-of-1.bin", "009a870e690b8ff1eea9076a33c6c5ea0d006884d17eb3726084129772c7c342"),
               ("covid_deaths", "meta.json", "7aeb3117fd68d59671b2c05e571725972ae2aa2e8aa52085e47aa01290bc5e8e"),
               ("hospital", "data-1-of-1.bin", "fff92555a70052e1b1f72869b3784112aa701fce5df3e62507cc67a4c0d298a3"),
               ("hospital", "meta.json", "c041fc0ba1b15ce3724ced93a1866f36f7febe48028c6a4bf7fa2dc8dc48d6ea"),
               ("project_tycho", "data-1-of-1.bin", "1b37f8ff6e38b1b75360283c6115c2093c346a537bb87f5c1f5b45216dc5d667"),
               ("project_tycho", "meta.json", "55d89e1fbc7ae23e88158d1d85d7b8038c1f7c9756d2b3518cdb802554ab4f37"),
               ("us_births", "data-1-of-1.bin", "113d170fd5295a8c46c73483fb18430e543264e39e7da30319c93d85c4e5948e"),
               ("us_births", "meta.json", "125c4f62aa0a37d8e1e463a1a1b1b4c86ad31f58a82ba8409ea5a66ec9171bfb")]]),
    Source("jhu_covid", "COVID-19 Data Repository by the CSSE at Johns Hopkins University (archived 2023)",
           "type-matched corpus: COVID-19", "CC BY 4.0", "yes, with attribution", "2026-11-09", 3,
           [File("confirmed_global.csv", "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/"
                 "csse_covid_19_data/csse_covid_19_time_series/time_series_covid19_confirmed_global.csv",
                 "e6234a59eec4359d2577358b5220e1a7e3da74c162913cdb7d882db1413f98c2"),
            File("confirmed_US.csv", "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/"
                 "csse_covid_19_data/csse_covid_19_time_series/time_series_covid19_confirmed_US.csv",
                 "e8fe5837b1a7ce09e6187ef778bf69fdcfa9fcd7015b1ba597f248b0736d8cf3")]),
    Source("vitaldb_hr", "VitalDB open dataset, Solar8000/HR track of 200 surgical cases",
           "type-matched corpus: heart rate", "CC BY 4.0 (registration agreement and data use agreement; no "
           "re-identification)", "yes, under CC BY 4.0", "2026-11-09", 3,
           [File("trks.csv.gz", "https://api.vitaldb.net/trks", None)],
           manual="The 200 cases are listed in src/distloss/data/vitaldb_hr_pick.csv (drawn on 2026-11-09 with "
                  "pandas .sample(200, random_state=0) from the Solar8000/HR tracks); each is fetched from "
                  "https://api.vitaldb.net/<tid>. Users should read the VitalDB data use agreement first."),
    Source("ecdc_erviss", "European Respiratory Virus Surveillance Summary (ECDC / WHO Europe), ILI and ARI rates",
           "type-matched corpus: respiratory infections", "repository EUPL-1.2; ECDC reuse policy (attribution)",
           "yes, with attribution (to confirm)", "2026-11-09", 3,
           [File("ILIARIRates.csv", "https://raw.githubusercontent.com/EU-ECDC/Respiratory_viruses_weekly_data/main/"
                 "data/ILIARIRates.csv", "b09494510024cbfc14ca06b78634e1521c6626301885169a4c71675f2b13bcb4")],
           live=True),
    Source("eurostat_births", "Eurostat demo_fmonth: live births by month", "type-matched corpus: births",
           "Eurostat reuse policy (free reuse with attribution)", "yes, with attribution (to confirm)", "2026-11-09", 3,
           [File("demo_fmonth.tsv", "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/demo_fmonth/"
                 "?format=TSV&compressed=false", "db86b9ae136df617b8b65d026591e119d52009862ec7bae299ac53b559b1f34c")],
           live=True),
    Source("sursaud", "Santé publique France, SurSaUD/OSCOUR: daily emergency visits by department and age",
           "type-matched corpus: emergency visits (France)", "Licence Ouverte / Open Licence 2.0", "yes", "2026-11-09", 3,
           [File("sursaud_dep.csv", "https://static.data.gouv.fr/resources/donnees-des-urgences-hospitalieres-et-de-"
                 "sos-medecins-relatives-a-lepidemie-de-covid-19/20250101-170008/sursaud-covid-quot-dep-2025-01-01-"
                 "18h00.csv", "46e94484b6d9b85b28696c4173cdbdf2bc46cd4a5e66ae6503b912383c129dba")]),
    Source("nyc_ed", "NYC DOHMH, emergency department visits by modified ZCTA (NYC Open Data 2nwg-uqyg)",
           "type-matched corpus: emergency visits (New York City)", "NYC Open Data terms of use (no explicit "
           "dataset license found)", "not redistributed (unclear)", "2026-11-09", 3,
           [File("nyc_last.csv", "https://data.cityofnewyork.us/resource/2nwg-uqyg.csv",
                 "33263535ddbde699b06a6e3a4c002f7e653ad11fe8e15b2702a71d4c0f99ab76",
                 {"$where": "extract_date='2022-12-05T00:00:00.000'",
                  "$select": "date,mod_zcta,total_ed_visits,ili_pne_visits,ili_pne_admissions",
                  "$limit": "2000000"})], live=True),
]
BY_KEY = {s.key: s for s in SOURCES}
#: the series of the type-matched corpus as built for the article (the pickle of the original repository)
MATCHED_SERIES_SHA256 = "33a1a1d7c18622da8ff6018e7c8c08e467c57437b777ab4c00a6562892b3574c"
