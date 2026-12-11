"""
Analyze dataset aggregate quality check properties.
"""

from collections import Counter
import gruanpy as gp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PATHS = {
    "HKO": r"apps\pblh_unc_v1\pkls\gdp_2024_HKO-RS-01.pkl",
    "LAU": r"apps\pblh_unc_v1\pkls\gdp_2024_LAU-RS-02.pkl",
    "LIN": r"apps\pblh_unc_v1\pkls\gdp_2024_LIN-RS-01.pkl",
}

def load_sites(paths=PATHS):
    return {site: gp.read_pkl(path) for site, path in paths.items()}

def count_nonempty(df_list):
    return sum(df is not None and not df.empty for df in df_list)

def get_drop_counts(dataset):
    return pd.Series(
        {pid: len(gdp.qc_results["altitude_drops"]) for pid, gdp in dataset.items()},
        dtype=int,
    )

def get_drop_locations(dataset):
    locs = {}
    for pid, gdp in dataset.items():
        df = gdp.qc_results["altitude_drops"]
        if df is None or df.empty:
            continue
        all_indices = []
        for lst in df["indices"]:
            all_indices.extend(lst)
        locs[pid] = all_indices
    return locs

def flatten_locations(loc_dict):
    return np.array([idx for locs in loc_dict.values() for idx in locs], dtype=float)

def check_alt_drops(sites):
    site_names = list(sites.keys())

    print("Altitude drop profiles:")
    for name, ds in sites.items():
        drops = [gdp.qc_results["altitude_drops"] for gdp in ds.values()]
        print(f"  {name}: {count_nonempty(drops)}")

    # 1. Drops per profile
    fig, axes = plt.subplots(1, len(site_names), figsize=(4 * len(site_names), 4), sharey=True)
    axes = np.atleast_1d(axes)

    for ax, name in zip(axes, site_names):
        counts = get_drop_counts(sites[name])
        upper = int(counts.max()) + 2 if not counts.empty else 2
        ax.hist(counts, bins=range(0, upper))
        ax.set_title(f"{name} – Number of altitude drops")
        ax.set_xlabel("Drops per profile")
    axes[0].set_ylabel("Count")

    plt.tight_layout()
    plt.show()

    # 2. Drop index locations
    fig, axes = plt.subplots(1, len(site_names), figsize=(4 * len(site_names), 4), sharey=True)
    axes = np.atleast_1d(axes)

    for ax, name in zip(axes, site_names):
        loc_flat = flatten_locations(get_drop_locations(sites[name]))
        if loc_flat.size > 0:
            ax.hist(loc_flat, bins=50)
        ax.set_title(f"{name} – Drop locations")
        ax.set_xlabel("Index")
    axes[0].set_ylabel("Frequency")

    plt.tight_layout()
    plt.show()

def get_data_missing_counts(dataset, cols=None):
    """Return a Series of total missing cell counts per profile PID from gdp.data."""
    counts = {}
    for pid, gdp in dataset.items():
        df = gdp.data if cols is None else gdp.data[cols]
        counts[pid] = int(df.isna().sum().sum())
    return pd.Series(counts, dtype=int)

def get_missing_by_variable(dataset, cols=None):
    """Aggregate missing cell counts per variable across all profiles in a site."""
    totals = Counter()
    for gdp in dataset.values():
        df = gdp.data if cols is None else gdp.data[cols]
        na_counts = df.isna().sum()
        for var, cnt in na_counts[na_counts > 0].items():
            totals[var] += int(cnt)
    return pd.Series(totals, dtype=int).sort_values(ascending=False)

def check_missing(sites, cols=None):
    """Summarize and plot missing values in gdp.data across sites."""
    print("\nMissing values in gdp.data:")
    site_counts = {}
    site_var_missing = {}

    for name, ds in sites.items():
        counts = get_data_missing_counts(ds, cols=cols)
        site_counts[name] = counts
        site_var_missing[name] = get_missing_by_variable(ds, cols=cols)

        nonzero = counts[counts > 0]
        q1, med, q3 = (
            np.percentile(nonzero, [25, 50, 75]) if len(nonzero) > 0 else (0, 0, 0)
        )
        print(
            f"  {name}: {len(nonzero)}/{len(counts)} profiles with missing values | "
            f"non-zero Q1={q1:.1f}, median={med:.1f}, Q3={q3:.1f}, max={counts.max()}"
        )

    # 1. Non-zero missing counts per profile across sites
    nonzero_series = [s[s > 0] for s in site_counts.values() if (s > 0).any()]
    if nonzero_series:
        all_pos = pd.concat(nonzero_series)
        bins = min(30, max(5, int(all_pos.nunique())))
        fig, ax = plt.subplots(figsize=(8, 4))
        for name, s in site_counts.items():
            pos = s[s > 0]
            if not pos.empty:
                ax.hist(pos, bins=bins, alpha=0.55, label=name)
        ax.set_title("Missing Values per Profile (Profiles with >0 Missing)")
        ax.set_xlabel("Missing cell count")
        ax.set_ylabel("Profiles")
        ax.legend()
        plt.tight_layout()
        plt.show()

    # 2. Top missing variables per site
    fig, axes = plt.subplots(1, len(sites), figsize=(5 * len(sites), 4))
    axes = np.atleast_1d(axes)
    for ax, (name, var_s) in zip(axes, site_var_missing.items()):
        if not var_s.empty:
            top = var_s.head(10).iloc[::-1]
            ax.barh(top.index, top.values)
        ax.set_title(f"{name} – Top Missing Variables")
        ax.set_xlabel("Total missing cells")
    plt.tight_layout()
    plt.show()

def _extract_at_indices(df, col, idxs):
    """Safely extract values at `idxs` using label lookup, falling back to 'N/A'."""
    if col not in df.columns:
        return ["N/A"] * len(idxs)
    try:
        series = df[col]
        return [series.loc[i] if i in series.index else "N/A" for i in idxs]
    except Exception:
        return ["N/A"] * len(idxs)

def _is_in_range(val, low, high):
    if isinstance(val, (int, float, np.number)) and not np.isnan(val):
        return low <= val <= high
    return False

def collect_site_violations(dataset, site_name):
    """
    Collect physics constraint violations for one site with variable values and altitudes.

    Excludes rows where:
      - variable is 'wvmr_mass' and any value is in [20000, 25000]
      - any altitude at violating indices is in [-20, 0]
    """
    entries = []

    for pid, gdp in dataset.items():
        pc = gdp.qc_results.get("physics_constraint")
        if pc is None or pc.empty:
            continue

        values_list = []
        alt_list = []
        keep_mask = []

        for _, row in pc.iterrows():
            var = row["variable"]
            idxs = row["indices"]

            vals = _extract_at_indices(gdp.data, var, idxs)
            alts = _extract_at_indices(gdp.data, "alt", idxs)

            exclude_wvmr = var == "wvmr_mass" and any(
                _is_in_range(v, 20000, 25000) for v in vals
            )
            exclude_alt = any(_is_in_range(a, -20, 0) for a in alts)

            keep_mask.append(not (exclude_wvmr or exclude_alt))
            values_list.append(vals)
            alt_list.append(alts)

        pc_enriched = pc.copy()
        pc_enriched["values"] = values_list
        pc_enriched["alt"] = alt_list
        pc_enriched = pc_enriched[keep_mask]

        if not pc_enriched.empty:
            entries.append(f"{site_name} | PID: {pid}\n{pc_enriched}\n")

    return entries

def check_physics_violations(sites, output_path="physics_violations_all_sites.txt"):
    """Print per-site physics violation counts and write filtered details to disk."""
    print("\nPhysics violations:")
    all_entries = []

    for name, ds in sites.items():
        all_entries.extend(collect_site_violations(ds, name))
    print(all_entries)

    with open(output_path, "w", encoding="utf-8") as f:
        for entry in all_entries:
            f.write(entry)
            f.write("\n" + "-" * 80 + "\n")

    print(f"Physics violations saved to: {output_path} ({len(all_entries)} profiles)")

def summarize_site_extremes(dataset, cols=None, top_n=5):
    """
    Compute min and max per numeric variable across all profiles in a site,
    along with the PID and altitude at those extreme points.
    """
    rows = []
    # Collect candidate numeric columns across profiles
    col_set = []
    for gdp in dataset.values():
        num_cols = (
            gdp.data.select_dtypes(include=[np.number]).columns
            if cols is None
            else [c for c in cols if c in gdp.data.columns]
        )
        for c in num_cols:
            if c not in col_set:
                col_set.append(c)

    for var in col_set:
        min_val = np.inf
        max_val = -np.inf
        min_info = ("N/A", np.nan)
        max_info = ("N/A", np.nan)
        per_pid_max = []
        per_pid_min = []

        for pid, gdp in dataset.items():
            df = gdp.data
            if var not in df.columns:
                continue
            s = pd.to_numeric(df[var], errors="coerce").dropna()
            if s.empty:
                continue

            p_min = s.min()
            p_max = s.max()
            p_min_idx = s.idxmin()
            p_max_idx = s.idxmax()

            min_alt = (
                df.loc[p_min_idx, "alt"]
                if "alt" in df.columns and p_min_idx in df.index
                else np.nan
            )
            max_alt = (
                df.loc[p_max_idx, "alt"]
                if "alt" in df.columns and p_max_idx in df.index
                else np.nan
            )

            per_pid_min.append((p_min, pid, min_alt))
            per_pid_max.append((p_max, pid, max_alt))

            if p_min < min_val:
                min_val = p_min
                min_info = (pid, min_alt)
            if p_max > max_val:
                max_val = p_max
                max_info = (pid, max_alt)

        if np.isfinite(min_val) or np.isfinite(max_val):
            per_pid_max.sort(key=lambda x: x[0], reverse=True)
            per_pid_min.sort(key=lambda x: x[0])
            rows.append({
                "variable": var,
                "min": min_val if np.isfinite(min_val) else np.nan,
                "min_pid": min_info[0],
                "min_alt": min_info[1],
                "max": max_val if np.isfinite(max_val) else np.nan,
                "max_pid": max_info[0],
                "max_alt": max_info[1],
                "top_max_pids": [(pid, round(float(val), 4)) for val, pid, _ in per_pid_max[:top_n]],
                "top_min_pids": [(pid, round(float(val), 4)) for val, pid, _ in per_pid_min[:top_n]],
            })

    return pd.DataFrame(rows)

def summarize_site_extremes(dataset, cols=None):
    """Compute min and max per numeric variable across all profiles in a site."""
    rows = []
    col_set = []
    for gdp in dataset.values():
        num_cols = (
            gdp.data.select_dtypes(include=[np.number]).columns
            if cols is None
            else [c for c in cols if c in gdp.data.columns]
        )
        for c in num_cols:
            if c not in col_set:
                col_set.append(c)

    for var in col_set:
        min_val = np.inf
        max_val = -np.inf

        for gdp in dataset.values():
            if var not in gdp.data.columns:
                continue
            s = pd.to_numeric(gdp.data[var], errors="coerce").dropna()
            if s.empty:
                continue
            min_val = min(min_val, s.min())
            max_val = max(max_val, s.max())

        if np.isfinite(min_val) or np.isfinite(max_val):
            rows.append({
                "variable": var,
                "min": min_val if np.isfinite(min_val) else np.nan,
                "max": max_val if np.isfinite(max_val) else np.nan,
            })

    return pd.DataFrame(rows)


def check_extremes(sites, cols=None):
    """Print minimum and maximum value per variable for each site."""
    summaries = {}
    for name, ds in sites.items():
        df_ext = summarize_site_extremes(ds, cols=cols)
        summaries[name] = df_ext
        print(f"\n=== Min / Max per variable: {name} ===")
        if df_ext.empty:
            print("  No numeric variables found.")
            continue
        print(df_ext.to_string(index=False))

    return summaries
if __name__ == "__main__":
    sites = load_sites()
    #check_alt_drops(sites)
    variables=['time', 
                'alt', 
                'temp',
                'rh',
                'press',
                'wvmr_mass',
                'wmeri', 
                'wzon']
    uncs=['alt_uc', 'alt_gph_uc_ucor', 'alt_gph_uc_tcor',
            'temp_uc', 'temp_uc_ucor', 'temp_uc_scor', 'temp_uc_tcor',
            'rh_uc', 'rh_uc_ucor', 'rh_uc_tcor',
            'press_uc', 'press_gnss_uc_ucor', 'press_gnss_uc_tcor',
            'wvmr_mass_uc', 'wvmr_mass_uc_ucor', 'wvmr_mass_uc_scor', 'wvmr_mass_uc_tcor',
            'wmeri_uc', 'wmeri_uc_ucor',
            'wzon_uc', 'wzon_uc_ucor']
    ucors=['alt_gph_uc_ucor', 
            'temp_uc_ucor', 
            'rh_uc_ucor',
            'press_gnss_uc_ucor',
            'wvmr_mass_uc_ucor', 
            'wmeri_uc_ucor',
            'wzon_uc_ucor']
    #check_missing(sites, cols=ucors)
    #check_physics_violations(sites)
    extremes_by_site = check_extremes(sites)

raise

if False: # summary plots
        
    def analyze_site(dataset, site_key):
        day_night = Counter()
        seasons = Counter()
        hours = Counter()   # <-- NEW: count launches per local hour

        for pid, gdp in dataset.items():
            utc = gp.get_utc_time(gdp)
            local = gp.to_local_time(utc, site_key)

            dn = gp.get_time_of_day(gdp)
            ss = gp.classify_season(local, site_key)
            hh = local.hour  # <-- local hour (0–23)

            day_night[dn] += 1
            seasons[ss] += 1
            hours[hh] += 1

        return day_night, seasons, hours

    hko_dn, hko_season, hko_hours = analyze_site(hko, "HKO")
    lau_dn, lau_season, lau_hours = analyze_site(lau, "LAU")
    lin_dn, lin_season, lin_hours = analyze_site(lin, "LIN")


    def prepare_stacked(counter_dicts, categories):
        stacked = []
        for counter in counter_dicts:
            stacked.append([counter.get(cat, 0) for cat in categories])
        return np.array(stacked)

    dn_categories = ["daytime", "nighttime"]#, "twilight"]
    season_categories = ["winter", "spring", "summer", "autumn"]

    dn_stacked = prepare_stacked([lin_dn, hko_dn, lau_dn], dn_categories)
    season_stacked = prepare_stacked([lin_season, hko_season, lau_season], season_categories)

    sites = ["LIN", "HKO", "LAU"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    ax = axes[0]
    bottom = np.zeros(len(sites))

    colors_dn = ["#1f77b4", "#ff7f0e"]#, "#9467bd"]  # day, night, twilight

    for i, cat in enumerate(dn_categories):
        ax.bar(sites, dn_stacked[:, i], bottom=bottom, label=cat, color=colors_dn[i])
        bottom += dn_stacked[:, i]

    ax.set_ylabel("Number of profiles")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc='lower center',
            bbox_to_anchor=(0.5, 1.02),
            ncol=2)
    
    ax = axes[1]
    bottom = np.zeros(len(sites))

    colors_season = ["#2ca02c", "#d62728", "#8c564b", "#17becf"]

    for i, cat in enumerate(season_categories):
        ax.bar(sites, season_stacked[:, i], bottom=bottom, label=cat, color=colors_season[i])
        bottom += season_stacked[:, i]

    ax.set_ylabel("Number of launches")
    ax.set_ylabel('')        # remove axis label
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc='lower center',
            bbox_to_anchor=(0.5, 1.02),
            ncol=2)

    plt.tight_layout()
    plt.subplots_adjust(
        top=0.775,
        bottom=0.10,
        left=0.10,
        right=0.95,
        hspace=0.20,
        wspace=0.25   # leggermente più largo del tuo 0.223
        )
    plt.show()

    print("\n================ FINAL QC SUMMARY ================\n")

    def count_nonempty(df_list):
        return sum([not df.empty for df in df_list])

    # --- Final counts per site ---
    def final_counts(site_dict, site_name):
        total = len(site_dict)

        # Missing data
        md = [gdp.qc_results["missing_data"] for pid, gdp in site_dict.items()]
        missing_profiles = count_nonempty(md)

        # Altitude drops
        ad = [gdp.qc_results["altitude_drops"] for pid, gdp in site_dict.items()]
        alt_drop_profiles = count_nonempty(ad)

        # Outliers
        out = [gdp.qc_results["detect_outliers"] for pid, gdp in site_dict.items()]
        outlier_profiles = count_nonempty(out)

        # Physics constraints
        pc = [gdp.qc_results["physics_constraint"] for pid, gdp in site_dict.items()]
        physics_profiles = count_nonempty(pc)

        print(f"{site_name}:")
        print(f"  Total profiles after filtering: {total}")
        print(f"  Profiles with missing data:     {missing_profiles}")
        print(f"  Profiles with altitude drops:   {alt_drop_profiles}")
        print(f"  Profiles with outliers:         {outlier_profiles}")
        print(f"  Profiles with physics issues:   {physics_profiles}")
        print()

    # Print summary for each site
    final_counts(hko, "HKO")
    final_counts(lau, "LAU")
    final_counts(lin, "LIN")

    print("==================================================\n")
