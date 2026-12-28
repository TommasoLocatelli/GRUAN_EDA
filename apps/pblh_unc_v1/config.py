"""Shared configuration, paths, and model definitions for pblh_unc_v1."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = APP_ROOT.parent.parent

DATA_DIR = REPO_ROOT / "data"
CACHE_DIR = APP_ROOT / "cache"
RAW_PKL_DIR = CACHE_DIR / "raw_pickles"
PREPROC_PKL_DIR = CACHE_DIR / "preprocessed"

RUNS_DIR = APP_ROOT / "runs"
REPORTS_DIR = APP_ROOT / "reports"

SITES: list[str] = ["HKO", "LAU", "LIN"]
SITE_ORDER: list[str] = ["LIN", "HKO", "LAU"]

RAW_SITE_FOLDERS: dict[str, Path] = {
    "HKO": DATA_DIR / "products_RS41-GDP-1_HKO-RS-01_2024",
    "LAU": DATA_DIR / "products_RS41-GDP-1_LAU-RS-02_2024",
    "LIN": DATA_DIR / "products_RS41-GDP-1_LIN-RS-01_2024",
}

RAW_PKL_PATHS: dict[str, Path] = {
    "HKO": RAW_PKL_DIR / "gdp_2024_HKO-RS-01.pkl",
    "LAU": RAW_PKL_DIR / "gdp_2024_LAU-RS-02.pkl",
    "LIN": RAW_PKL_DIR / "gdp_2024_LIN-RS-01.pkl",
}

PREPROC_PATHS: dict[str, Path] = {
    "HKO": PREPROC_PKL_DIR / "gdp_2024_HKO_preprocessed.pkl",
    "LAU": PREPROC_PKL_DIR / "gdp_2024_LAU_preprocessed.pkl",
    "LIN": PREPROC_PKL_DIR / "gdp_2024_LIN_preprocessed.pkl",
}

FLAGGED_PIDS_PATH: Path = APP_ROOT / "1.3_flagged_pids.txt"

VARIABLES: list[str] = ["alt", "theta_v", "rh", "wzon", "wmeri"]
MODEL_FAMILIES: list[str] = ["LLL", "LLT", "DetLLT"]
VARIANTS: list[str] = [
    "mle",
    "fixed_uc",
    "fixed_uc_ucor",
    "fixed_uc_ucor_bias_uc_cor",
]
OPTIMIZERS: list[str] = ["powell", "lbfgs", "nm"]
PBLH_METHODS: list[str] = ["pblh_pm", "pblh_theta", "pblh_rh", "pblh_Ri"]

DEFAULT_RUN_ID: str = os.environ.get("PBLH_RUN_ID", "default")


@dataclass(frozen=True)
class RunLayout:
    run_id: str = DEFAULT_RUN_ID
    runs_root: Path = RUNS_DIR
    reports_root: Path = REPORTS_DIR

    @property
    def root(self) -> Path:
        return self.runs_root / self.run_id

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def fits_dir(self) -> Path:
        return self.root / "fits"

    @property
    def assessments_dir(self) -> Path:
        return self.root / "assessments"

    @property
    def pblh_dir(self) -> Path:
        return self.root / "pblh"

    def report_dir(self, stage: str) -> Path:
        return self.reports_root / stage

    def ensure(self) -> "RunLayout":
        for p in (self.logs_dir, self.fits_dir, self.assessments_dir, self.pblh_dir):
            p.mkdir(parents=True, exist_ok=True)
        return self