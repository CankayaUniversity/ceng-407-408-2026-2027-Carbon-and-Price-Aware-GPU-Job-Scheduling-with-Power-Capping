"""Shared settings for the EPİAŞ data pipeline."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
HOURLY_PATH = PROCESSED_DIR / "hourly.parquet"
MANIFEST_PATH = RAW_DIR / "MANIFEST.csv"

# Months to download. There is no end month: updates go up to the last complete month.
START = "2021-01"
CALLS = ["ptf", "rt-gen", "ren-ul-gen", "kgup-v1"]
CALL_START = {"kgup-v1": "2023-01"}   # kgup-v1 is all zeros before 2023-01
# The last 3 months are always downloaded again: ren-ul-gen arrives 1-2 months late
# and its values can change.
REVISION_MONTHS = 3

# EPİAŞ allows only a few requests per minute.
REQUEST_DELAY_S = 1
RATE_LIMIT_WAIT_S = 60
MAX_ATTEMPTS = 5


# tCO2/MWh (= kgCO2/kWh)
# Fossil: T.C. ETKB, "Türkiye Elektrik Üretimi ve Elektrik Tüketim Noktası
#   Emisyon Faktörleri (2023)", 2025.
# Geothermal: M. Akın, T. Orucu, T. Fridriksson, "Characterizing the Declining
#   CO2 Emissions from Turkish Geothermal Power Plants", Stanford Geothermal
#   Workshop, 2020.
EMISSION_FACTORS = {
    "lignite": 1.122, "asphaltiteCoal": 1.078, "blackCoal": 1.045,
    "importCoal": 0.800, "naturalGas": 0.400,
    "lng": 0.400,     # not in the ETKB list; assumed equal to naturalGas
    "fueloil": 1.240,
    "naphta": 1.240,  # not in the ETKB list; assumed equal to fueloil
    "geothermal": 0.580,
    "dammedHydro": 0.0, "river": 0.0, "wind": 0.0, "sun": 0.0,
    "biomass": 0.0, "wasteheat": 0.0,
}


# kgup-v1 uses Turkish names. This maps them to the rt-gen names.
# kgup-v1 `diger` and the rt-gen-only asphaltiteCoal, lng and wasteheat have no match
# (~0.5% of generation).
KGUP_TO_RTGEN = {
    "linyit": "lignite", "tasKomur": "blackCoal", "ithalKomur": "importCoal",
    "dogalgaz": "naturalGas", "fuelOil": "fueloil", "nafta": "naphta",
    "jeotermal": "geothermal", "barajli": "dammedHydro", "akarsu": "river",
    "ruzgar": "wind", "gunes": "sun", "biokutle": "biomass",
}

# Columns the build needs from each call. A download without them is not saved.
COLUMNS = {
    "ptf": ["date", "price", "priceEur"],
    "rt-gen": ["date", "total", "importExport", *EMISSION_FACTORS],
    "ren-ul-gen": ["date", "toplam"],
    "kgup-v1": ["date", *KGUP_TO_RTGEN],
}
