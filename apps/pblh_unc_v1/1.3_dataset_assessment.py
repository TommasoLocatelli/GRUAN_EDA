"""
Dataset-wide per-column quality summary across all sites and profiles:
- total missing value count
- number of profiles with missing values
- longest consecutive missing run
- overall rounded min and max values
- export PIDs with >10 consecutive NAs in any selected column or alt_uc > threshold
- print and save summary tables before and after excluding flagged PIDs
"""

from pathlib import Path
import gruanpy as gp
import numpy as np
import pandas as pd

PATHS = {
    "HKO": Path(r"apps\pblh_unc_v1\pkls\gdp_2024_HKO-RS-01.pkl"),
    "LAU": Path(r"apps\pblh_unc_v1\pkls\gdp_2024_LAU-RS-02.pkl"),
    "LIN": Path(r"apps\pblh_unc_v1\pkls\gdp_2024_LIN-RS-01.pkl"),
}


def load_sites(paths: dict[str, Path] = PATHS) -> dict[str, dict]:
    """Load site datasets keyed by profile ID (pid)."""
    return {site: gp.read_pkl(path) for site, path in paths.items()}


def max_consecutive_na(series: pd.Series) -> int:
    """Return the length of the longest run of consecutive missing values."""
    is_na = series.isna().to_numpy(dtype=bool)
    if not is_na.any():
        return 0

    padded = np.concatenate(([False], is_na, [False]))
    starts = np.flatnonzero(padded[1:] & ~padded[:-1])
    ends = np.flatnonzero(~padded[1:] & padded[:-1])
    return int((ends - starts).max())


def summarize_dataset(
    sites: dict[str, dict],
    cols: list[str] | None = None,
    round_decimals: int = 3,
) -> pd.DataFrame:
    """Return one summary DataFrame across all sites and profiles, one row per column."""
    target_cols: list[str] = []
    for dataset in sites.values():
        for gdp in dataset.values():
            df_cols = (
                list(gdp.data.columns)
                if cols is None
                else [c for c in cols if c in gdp.data.columns]
            )
            for col in df_cols:
                if col not in target_cols:
                    target_cols.append(col)

    columns_out = [
        "total_missing",
        "profiles_with_missing",
        "max_consecutive_na",
        "min",
        "max",
    ]
    rows = []

    for col in target_cols:
        total_missing = 0
        profiles_with_missing = 0
        max_run = 0
        overall_min = np.inf
        overall_max = -np.inf

        for dataset in sites.values():
            for gdp in dataset.values():
                if col not in gdp.data.columns:
                    continue

                s = gdp.data[col]
                na_count = int(s.isna().sum())
                if na_count > 0:
                    total_missing += na_count
                    profiles_with_missing += 1
                    max_run = max(max_run, max_consecutive_na(s))

                numeric_s = pd.to_numeric(s, errors="coerce").dropna()
                if not numeric_s.empty:
                    overall_min = min(overall_min, float(numeric_s.min()))
                    overall_max = max(overall_max, float(numeric_s.max()))

        min_val = (
            round(overall_min, round_decimals) if np.isfinite(overall_min) else np.nan
        )
        max_val = (
            round(overall_max, round_decimals) if np.isfinite(overall_max) else np.nan
        )

        rows.append({
            "column": col,
            "total_missing": total_missing,
            "profiles_with_missing": profiles_with_missing,
            "max_consecutive_na": max_run,
            "min": min_val,
            "max": max_val,
        })

    if not rows:
        return pd.DataFrame(columns=columns_out)

    return pd.DataFrame(rows).set_index("column")


def find_flagged_pids(
    sites: dict[str, dict],
    cols: list[str] | None = None,
    max_na_threshold: int = 10,
    alt_uc_threshold: float = 100.0,
) -> list[str]:
    """
    Return unique profile IDs (pid) where:
    - any column in `cols` (or all columns if `cols` is None) has > `max_na_threshold` consecutive NAs, or
    - `alt_uc` has any value > `alt_uc_threshold`.
    """
    flagged_pids: list[str] = []
    seen: set[str] = set()

    for dataset in sites.values():
        for pid, gdp in dataset.items():
            df = gdp.data
            target_cols = (
                list(df.columns) if cols is None else [c for c in cols if c in df.columns]
            )

            has_long_na_run = any(
                max_consecutive_na(df[col]) > max_na_threshold for col in target_cols
            )

            has_high_alt_uc = False
            if "alt_uc" in df.columns:
                alt_uc_num = pd.to_numeric(df["alt_uc"], errors="coerce")
                has_high_alt_uc = bool((alt_uc_num > alt_uc_threshold).any())

            if (has_long_na_run or has_high_alt_uc) and pid not in seen:
                seen.add(pid)
                flagged_pids.append(pid)

    return flagged_pids


def filter_sites(sites: dict[str, dict], excluded_pids: set[str]) -> dict[str, dict]:
    """Return a copy of `sites` with any `pid` in `excluded_pids` removed."""
    return {
        site: {pid: gdp for pid, gdp in dataset.items() if pid not in excluded_pids}
        for site, dataset in sites.items()
    }


def save_flagged_pids(
    pids: list[str],
    output_path: Path | str = Path("flagged_pids.txt"),
) -> Path:
    """Write one profile ID per line to `output_path` and return the saved Path."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(pids) + ("\n" if pids else ""), encoding="utf-8")
    return out


def save_summary_table(
    table: pd.DataFrame,
    output_path: Path | str,
    float_decimals: int = 3,
) -> Path:
    """Save a summary DataFrame to CSV or text depending on suffix and return the Path."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".csv":
        table.to_csv(out, float_format=f"%.{float_decimals}f")
    else:
        out.write_text(
            table.to_string(float_format=lambda x: f"{x:.{float_decimals}f}") + "\n",
            encoding="utf-8",
        )
    return out


if __name__ == "__main__":
    selected_cols = [
        "time",
        "alt", "alt_uc", "alt_gph_uc_ucor", "alt_gph_uc_tcor",
        "temp", "temp_uc", "temp_uc_ucor", "temp_uc_scor", "temp_uc_tcor",
        "theta_v", "theta_v_uc_ucor", "theta_v_uc_cor",
        "rh", "rh_uc", "rh_uc_ucor", "rh_uc_tcor",
        "press", "press_uc", "press_gnss_uc_ucor", "press_gnss_uc_tcor",
        "wvmr_mass", "wvmr_mass_uc", "wvmr_mass_uc_ucor", "wvmr_mass_uc_scor", "wvmr_mass_uc_tcor",
        "wmeri", "wmeri_uc", "wmeri_uc_ucor",
        "wzon", "wzon_uc", "wzon_uc_ucor",
    ]

    out_dir = Path(r"apps\pblh_unc_v1")

    sites = load_sites()
    summary_table = summarize_dataset(sites, cols=selected_cols, round_decimals=3)
    print("=== Before excluding flagged PIDs ===")
    print(summary_table.to_string(float_format=lambda x: f"{x:.3f}"))
    raw_table_path = save_summary_table(summary_table, out_dir / "1.3_summary_before.csv")

    flagged = find_flagged_pids(
        sites,
        cols=selected_cols,
        max_na_threshold=10,
        alt_uc_threshold=500.0,
    )
    flagged_set = set(flagged)
    saved_file = save_flagged_pids(flagged, output_path=out_dir / "1.3_flagged_pids.txt")

    print(f"\nFlagged PIDs saved to {saved_file}:")
    for site, dataset in sites.items():
        site_flagged_count = sum(1 for pid in dataset if pid in flagged_set)
        print(f"  {site}: {site_flagged_count}/{len(dataset)}")

    clean_sites = filter_sites(sites, flagged_set)
    clean_summary_table = summarize_dataset(clean_sites, cols=selected_cols, round_decimals=3)
    print("\n=== After excluding flagged PIDs ===")
    print(clean_summary_table.to_string(float_format=lambda x: f"{x:.3f}"))
    clean_table_path = save_summary_table(clean_summary_table, out_dir / "1.3_summary_after.csv")

    print(f"\nSaved summary tables to {raw_table_path} and {clean_table_path}")