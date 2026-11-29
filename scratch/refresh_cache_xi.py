#!/usr/bin/env python3
"""Refresh stale xi and rc_over_xi columns across all scratch/*.pkl caches."""

import pickle
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BG_CSV = ROOT / "figure" / "bg_angular_correlation" / "bg_angular_correlation_length_per_experiment.csv"
BG_BAK = ROOT / "figure" / "bg_angular_correlation" / "bg_angular_correlation_length_per_experiment.csv.unfiltered.bak"
SCRATCH = ROOT / "scratch"

RAD_UM = {
    "beads06um": 0.315,
    "beads1um": 0.59,
    "beads3um": 1.685,
    "beads5um": 2.50,
    "beads7um": 3.62,
    "beads20um": 10.0,
}


def atomic_pickle_dump(obj, path: Path) -> None:
    tmp = path.with_suffix(".pkl.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    tmp.replace(path)


def build_xi_map() -> dict[str, float]:
    df_bg = pd.read_csv(BG_CSV)
    xi_map = {str(r["exp_dir"]).strip(): float(r["xi_um"]) for _, r in df_bg.iterrows()}
    if BG_BAK.exists():
        df_bak = pd.read_csv(BG_BAK)
        for _, r in df_bak.iterrows():
            ed = str(r["exp_dir"]).strip()
            if ed not in xi_map:
                xi_map[ed] = float(r["xi_um"])
    return xi_map


def map_exp(series: pd.Series, xi_map: dict[str, float], label: str) -> pd.Series:
    mapped = series.astype(str).str.strip().map(xi_map)
    if mapped.isna().any():
        missing = sorted(series[mapped.isna()].astype(str).unique().tolist())
        raise ValueError(f"[{label}] Missing exp_dir in xi_map: {missing}")
    return mapped.astype(float)


def main() -> None:
    xi_map = build_xi_map()

    # 1. contrast_inst_cache.pkl
    p = SCRATCH / "contrast_inst_cache.pkl"
    df_inst = pd.read_pickle(p)
    df_inst["xi"] = map_exp(df_inst["exp_dir"], xi_map, p.name)
    df_inst["rc_over_xi"] = df_inst["radius_um"].astype(float) / df_inst["xi"]
    assert not df_inst["rc_over_xi"].isna().any()
    atomic_pickle_dump(df_inst, p)
    print(f"Updated {p.name}: {len(df_inst)} rows")

    # 2. contrast_imsd_cache.pkl
    p = SCRATCH / "contrast_imsd_cache.pkl"
    df = pd.read_pickle(p)
    df["xi"] = map_exp(df["exp_dir"], xi_map, p.name)
    df["rc_over_xi"] = df["radius_um"].astype(float) / df["xi"]
    assert not df["rc_over_xi"].isna().any()
    atomic_pickle_dump(df, p)
    print(f"Updated {p.name}: {len(df)} rows")

    # 3. df_inst_cache.pkl
    p = SCRATCH / "df_inst_cache.pkl"
    df = pd.read_pickle(p)
    df["xi"] = map_exp(df["exp_dir"], xi_map, p.name)
    df["rc_over_xi"] = df["radius_um"].astype(float) / df["xi"]
    assert not df["rc_over_xi"].isna().any()
    atomic_pickle_dump(df, p)
    print(f"Updated {p.name}: {len(df)} rows")

    # 4. footprint_heterogeneity_cache.pkl
    p = SCRATCH / "footprint_heterogeneity_cache.pkl"
    df = pd.read_pickle(p)
    xi_s = map_exp(df["exp_dir"], xi_map, p.name)
    df["rc_over_xi"] = df["radius_um"].astype(float) / xi_s
    assert not df["rc_over_xi"].isna().any()
    atomic_pickle_dump(df, p)
    print(f"Updated {p.name}: {len(df)} rows")

    # 5. footprint_inner_radius_sweep_cache.pkl
    p = SCRATCH / "footprint_inner_radius_sweep_cache.pkl"
    df = pd.read_pickle(p)
    df["xi_um"] = map_exp(df["exp_dir"], xi_map, p.name)
    rad_s = df["bead_name"].astype(str).str.strip().map(RAD_UM)
    assert not rad_s.isna().any(), f"Missing RAD_UM in {p.name}"
    df["rc_over_xi"] = rad_s.astype(float) / df["xi_um"]
    assert not df["rc_over_xi"].isna().any()
    atomic_pickle_dump(df, p)
    print(f"Updated {p.name}: {len(df)} rows")

    # 6. gmm_run_tumble_per_point_hist_cache.pkl
    p = SCRATCH / "gmm_run_tumble_per_point_hist_cache.pkl"
    with open(p, "rb") as f:
        recs = pickle.load(f)
    for r in recs:
        ed = str(r["exp_dir"]).strip()
        if ed not in xi_map:
            raise ValueError(f"[{p.name}] Missing exp_dir: {ed}")
        r["rc_over_xi"] = (float(r["diameter_um"]) / 2.0) / xi_map[ed]
    atomic_pickle_dump(recs, p)
    print(f"Updated {p.name}: {len(recs)} records")

    # 7. harmonics_frames.pkl
    p = SCRATCH / "harmonics_frames.pkl"
    df = pd.read_pickle(p)
    xi_s = map_exp(df["exp"], xi_map, p.name)
    rad_s = df["bead"].astype(str).str.strip().map(RAD_UM)
    assert not rad_s.isna().any(), f"Missing RAD_UM in {p.name}"
    df["rcxi"] = rad_s.astype(float) / xi_s
    assert not df["rcxi"].isna().any()
    atomic_pickle_dump(df, p)
    print(f"Updated {p.name}: {len(df)} rows")

    # 8. nematic_transport_cache.pkl
    p = SCRATCH / "nematic_transport_cache.pkl"
    df = pd.read_pickle(p)
    df["xi_um"] = map_exp(df["exp_dir"], xi_map, p.name)
    df["scaled_radius"] = df["radius_um"].astype(float) / df["xi_um"]
    assert not df["scaled_radius"].isna().any()
    atomic_pickle_dump(df, p)
    print(f"Updated {p.name}: {len(df)} rows")

    # 9. per_point_v_dot_u_hist_cache.pkl
    p = SCRATCH / "per_point_v_dot_u_hist_cache.pkl"
    with open(p, "rb") as f:
        recs = pickle.load(f)
    for r in recs:
        ed = str(r["exp_dir"]).strip()
        b = str(r["bead_name"]).strip()
        if ed not in xi_map:
            raise ValueError(f"[{p.name}] Missing exp_dir: {ed}")
        r["rc_over_xi"] = RAD_UM[b] / xi_map[ed]
    atomic_pickle_dump(recs, p)
    print(f"Updated {p.name}: {len(recs)} records")

    # 10. three_models_imsd_cache.pkl
    p = SCRATCH / "three_models_imsd_cache.pkl"
    df = pd.read_pickle(p)
    xi_s = map_exp(df["exp_dir"], xi_map, p.name)
    df["rc_over_xi"] = df["radius_um"].astype(float) / xi_s
    assert not df["rc_over_xi"].isna().any()
    atomic_pickle_dump(df, p)
    print(f"Updated {p.name}: {len(df)} rows")

    # 11. xi_time_window_cache_w200.pkl
    p = SCRATCH / "xi_time_window_cache_w200.pkl"
    with open(p, "rb") as f:
        xw = pickle.load(f)
    win = xw["win"].copy()
    win["xi_movie_um"] = map_exp(win["exp_dir"], xi_map, f"{p.name}:win")
    xw["win"] = win
    chk = xw["check"].copy()
    chk["xi_ref"] = map_exp(chk["exp_dir"], xi_map, f"{p.name}:check")
    xw["check"] = chk
    atomic_pickle_dump(xw, p)
    print(f"Updated {p.name}: win={len(win)}, check={len(chk)}")

    # Derive canonical particle-level means from refreshed contrast_inst_cache.pkl
    p_agg = df_inst.groupby(["bead_name", "exp_dir", "particle"], as_index=False).agg(
        xi=("xi", "first"),
        rc_over_xi=("rc_over_xi", "first"),
    )
    cond = p_agg.groupby("bead_name", as_index=False).agg(
        n_particles=("particle", "count"),
        xi_mean=("xi", "mean"),
        rc_over_xi_mean=("rc_over_xi", "mean"),
        rc_over_xi_sem=("rc_over_xi", lambda s: float(s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else 0.0),
    )
    cond_rc_map = dict(zip(cond["bead_name"], cond["rc_over_xi_mean"]))
    cond_xi_map = dict(zip(cond["bead_name"], cond["xi_mean"]))
    print("\nCanonical condition-level values from contrast_inst_cache.pkl:")
    print(cond.to_string(index=False))

    # 12. speed_vs_flow_bootstrap_summary.pkl
    p = SCRATCH / "speed_vs_flow_bootstrap_summary.pkl"
    df = pd.read_pickle(p)
    df["rc_over_xi"] = df["bead_name"].astype(str).str.strip().map(cond_rc_map)
    assert not df["rc_over_xi"].isna().any()
    atomic_pickle_dump(df, p)
    print(f"Updated {p.name}: {len(df)} rows")

    # 13. speed_vs_flow_summary.pkl
    p = SCRATCH / "speed_vs_flow_summary.pkl"
    df = pd.read_pickle(p)
    df["rc_over_xi"] = df["bead_name"].astype(str).str.strip().map(cond_rc_map)
    assert not df["rc_over_xi"].isna().any()
    atomic_pickle_dump(df, p)
    print(f"Updated {p.name}: {len(df)} rows")

    # 14. velocity_decomposition_identity_summary.pkl
    p = SCRATCH / "velocity_decomposition_identity_summary.pkl"
    df = pd.read_pickle(p)
    df["xi_um"] = df["bead_name"].astype(str).str.strip().map(cond_xi_map)
    df["rc_over_xi"] = df["bead_name"].astype(str).str.strip().map(cond_rc_map)
    assert not df["rc_over_xi"].isna().any()
    atomic_pickle_dump(df, p)
    print(f"Updated {p.name}: {len(df)} rows")


if __name__ == "__main__":
    main()
