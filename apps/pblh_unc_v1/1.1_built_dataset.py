"""Read GRUAN GDP NetCDF files and build per-site raw pickles in cache/raw_pickles/."""

from __future__ import annotations

import argparse
import gc
import pickle
import time
import traceback
from datetime import datetime
from pathlib import Path

import tqdm

import gruanpy as gp
from config import RAW_PKL_DIR, RAW_PKL_PATHS, RAW_SITE_FOLDERS, RunLayout, SITES

TO_DROP = {"theta_v", "theta_v_uc_ucor", "theta_v_uc_cor"}
COLUMNS = [c for c in gp.COLUMNS_OF_INTEREST if c not in TO_DROP]


def _make_logger(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(msg + "\n")

    return log


def build_site_dataset(
    site: str,
    folder: Path,
    output_path: Path,
    log,
    upper_bound: float = 4000.0,
    filter_lin_synoptic: bool = True,
    max_profiles: int | None = None,
) -> Path | None:
    dataset: dict = {}

    if not folder.is_dir():
        log(f"[{site}] Warning: folder not found -> {folder}")
        return None

    nc_files = sorted(folder.glob("*.nc"))
    log(f"[{site}] {folder}: {len(nc_files)} .nc files")

    if not nc_files:
        log(f"[{site}] No .nc files found in {folder}")
        return None

    if site == "LIN" and filter_lin_synoptic:
        nc_files = [
            f for f in nc_files if ("T000000" in f.name or "T120000" in f.name)
        ]
        log(f"[{site}] Keeping only T00 and T12 files: {len(nc_files)} found")

    if max_profiles is not None:
        nc_files = nc_files[:max_profiles]
        log(f"[{site}] Limiting to first {len(nc_files)} .nc files")

    for nc in tqdm.tqdm(nc_files, desc=f"{site} GDP"):
        try:
            gdp = gp.read_gdp(nc, upper_bound=upper_bound, columns=COLUMNS)
            pid = gdp.get_global_attr("g.Product.Id")
            if pid is None:
                raise KeyError("Missing global attribute 'g.Product.Id'")
            pid = str(pid)

            tod = gp.get_time_of_day(gdp)
            if tod == "twilight":
                log(f"[{site}] Skip twilight, Product.Id={pid} ({nc.name})")
                continue

            if pid in dataset:
                log(f"[{site}] Duplicate Product.Id={pid} (skipping {nc.name})")
                continue

            dataset[pid] = gdp
        except Exception as exc:
            log(f"[{site}] Error reading {nc}: {exc}")
            log(traceback.format_exc().rstrip())

    log(f"[{site}] Total unique profiles loaded: {len(dataset)}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(dataset, f, protocol=pickle.HIGHEST_PROTOCOL)

    log(f"[{site}] Dataset saved to: {output_path}")

    del dataset, nc_files
    gc.collect()
    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build raw per-site GRUAN GDP pickles.")
    parser.add_argument("--sites", nargs="+", default=SITES, choices=SITES)
    parser.add_argument("--run-id", default=None, help="Run ID for logs under runs/<run_id>/logs.")
    parser.add_argument("--upper-bound", type=float, default=4000.0)
    parser.add_argument(
        "--max-profiles",
        type=int,
        default=None,
        help="Limit the number of .nc files processed per site.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory for output pickles (defaults to config RAW_PKL_DIR).",
    )
    parser.add_argument(
        "--no-lin-filter",
        action="store_true",
        help="Include all LIN launch times instead of only T000000 and T120000.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    layout = RunLayout(run_id=args.run_id) if args.run_id else RunLayout()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = layout.logs_dir / f"gdp_loader_{stamp}.log"
    log = _make_logger(log_path)

    out_dir = args.output_dir if args.output_dir is not None else RAW_PKL_DIR

    start_time = time.time()
    for site in args.sites:
        default_path = RAW_PKL_PATHS[site]
        output_path = (
            default_path if args.output_dir is None else out_dir / default_path.name
        )
        build_site_dataset(
            site=site,
            folder=RAW_SITE_FOLDERS[site],
            output_path=output_path,
            log=log,
            upper_bound=args.upper_bound,
            filter_lin_synoptic=not args.no_lin_filter,
            max_profiles=args.max_profiles,
        )

    elapsed = time.time() - start_time
    log(f"Total execution time: {elapsed:.2f} seconds")
    log(f"Log saved to: {log_path}")
    print(f"Done in {elapsed:.2f}s. Log: {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

    three_test = """
python apps\pblh_unc_v1\1.1_built_dataset.py --run-id three_test --max-profiles 3 --output-dir apps\pblh_unc_v1\cache\raw_pickles_three_test
    """

    whole_dataset="""
$env:PYTHONPATH = "apps\pblh_unc_v1"
python apps\pblh_unc_v1\1.1_built_dataset.py --run-id full --sites HKO
python apps\pblh_unc_v1\1.1_built_dataset.py --run-id full --sites LAU
python apps\pblh_unc_v1\1.1_built_dataset.py --run-id full --sites LIN
    """