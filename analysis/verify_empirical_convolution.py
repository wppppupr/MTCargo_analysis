#!/usr/bin/env python3
"""
verify_empirical_convolution.py

GvM モデルを仮定せず、実験から直接抽出した相対角の経験分布 K_emp(phi) と
微小管円盤内の相対角分布 P_MT(alpha) から巡回畳み込み
    P_cargo(theta_pt) ?= (K_emp * ~P_MT)(theta_pt)
（theta_pt = theta_v - theta_u_i = (theta_v - theta_bulk) - (theta_u_i - theta_bulk) = phi - alpha）
を検証するスクリプト。

2 種類の経験カーネルを評価する:
  1. サイズ別カーネル K_emp(phi; R_c): 各サイズの実験データから直接得た応答分布
  2. 共通基準カーネル K_emp(phi; 0.63 um): 最小粒径 0.63 um の応答分布を全サイズへ適用

入力キャッシュ:
  - scratch/per_point_v_dot_u_hist_cache.pkl
  - scratch/contrast_inst_cache.pkl
  - scratch/mt_disk_angle_hist_B36_cache.pkl

出力先:
  - figure/per_point_v_dot_u/empirical_convolution_curves_B36.csv
  - figure/per_point_v_dot_u/empirical_convolution_summary.csv
  - figure/per_point_v_dot_u/empirical_convolution_6panels.{png,svg}
  - figure/per_point_v_dot_u/empirical_convolution_summary_vs_rc_xi.{png,svg}
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from libs.experiment_cutoff import is_excluded_experiment, is_excluded_particle

PT_CACHE = REPO_ROOT / "scratch" / "per_point_v_dot_u_hist_cache.pkl"
INST_CACHE = REPO_ROOT / "scratch" / "contrast_inst_cache.pkl"
MT_B36_CACHE = REPO_ROOT / "scratch" / "mt_disk_angle_hist_B36_cache.pkl"

NAS_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads"),
]
OUT_DIRS = [REPO_ROOT / "figure" / "per_point_v_dot_u"] + [
    p / "figure" / "per_point_v_dot_u" for p in NAS_CANDIDATES if p.exists()
]

B_BINS = 36
BINS_TH = np.linspace(-np.pi, np.pi, B_BINS + 1)
TH_CENTERS = 0.5 * (BINS_TH[:-1] + BINS_TH[1:])
DTH = float(BINS_TH[1] - BINS_TH[0])
P_ISO = 1.0 / (2.0 * np.pi)
B_BOOT = 1000

BEADS_META = [
    ("beads06um", 0.63, "#dfca57", "o"),
    ("beads1um", 1.18, "#afa471", "^"),
    ("beads3um", 3.37, "#838179", "s"),
    ("beads5um", 5.00, "#5c616e", "p"),
    ("beads7um", 7.24, "#2e416d", "h"),
    ("beads20um", 20.0, "#00224e", "D"),
]

# Precompute discrete Fourier matrix on true bin centers for exact circular convolution of theta = phi - alpha
_HARMONIC_MODES = np.arange(-(B_BINS // 2 - 1), B_BINS // 2)
_E_MAT = np.exp(-1j * np.outer(_HARMONIC_MODES, TH_CENTERS))
_E_NYQ = np.cos((B_BINS // 2) * TH_CENTERS)


def wrap_angle(ang: np.ndarray) -> np.ndarray:
    return (ang + np.pi) % (2.0 * np.pi) - np.pi


def circ_conv_diff_b36(q_k: np.ndarray, q_mt: np.ndarray) -> np.ndarray:
    """Circular convolution for theta_pt = phi - alpha on B_BINS uniform bins via exact Fourier modes on bin centers."""
    q_k_norm = np.asarray(q_k, dtype=float)
    q_mt_norm = np.asarray(q_mt, dtype=float)
    q_k_norm = q_k_norm / np.sum(q_k_norm)
    q_mt_norm = q_mt_norm / np.sum(q_mt_norm)

    c_k = _E_MAT @ q_k_norm
    c_mt = _E_MAT @ q_mt_norm
    c_prod = c_k * np.conj(c_mt)

    c_nyq = float((_E_NYQ @ q_k_norm) * (_E_NYQ @ q_mt_norm))
    pdf = (np.real(_E_MAT.conj().T @ c_prod) + c_nyq * _E_NYQ) / (2.0 * np.pi)
    pdf = np.maximum(pdf, 0.0)
    pdf_sum = float(np.sum(pdf)) * DTH
    if pdf_sum > 0.0:
        pdf /= pdf_sum
    return pdf


def circ_conv_diff_box(q_k: np.ndarray, q_mt: np.ndarray) -> np.ndarray:
    """Piecewise-constant direct circular convolution (0.5/0.5 bin split) for cross-checking."""
    q_k_norm = np.asarray(q_k, dtype=float) / np.sum(q_k)
    q_mt_norm = np.asarray(q_mt, dtype=float) / np.sum(q_mt)
    q_out = np.zeros(B_BINS, dtype=float)
    half = B_BINS // 2
    for m in range(B_BINS):
        for j in range(B_BINS):
            w = q_k_norm[m] * q_mt_norm[j]
            q_out[(m - j + half - 1) % B_BINS] += 0.5 * w
            q_out[(m - j + half) % B_BINS] += 0.5 * w
    return q_out / DTH


def kl_vs_iso(pdf: np.ndarray) -> float:
    q = np.asarray(pdf, dtype=float) * DTH
    m = q > 0.0
    return float(np.sum(q[m] * np.log(B_BINS * q[m])))


def kl_div(p_pdf: np.ndarray, q_pdf: np.ndarray) -> float:
    p = np.asarray(p_pdf, dtype=float) * DTH
    q = np.maximum(np.asarray(q_pdf, dtype=float) * DTH, 1e-15)
    m = p > 0.0
    return float(np.sum(p[m] * np.log(p[m] / q[m])))


def js_div(p_pdf: np.ndarray, q_pdf: np.ndarray) -> float:
    m_pdf = 0.5 * (np.asarray(p_pdf, dtype=float) + np.asarray(q_pdf, dtype=float))
    return 0.5 * kl_div(p_pdf, m_pdf) + 0.5 * kl_div(q_pdf, m_pdf)


def rmse_pdf(p_pdf: np.ndarray, q_pdf: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(p_pdf, dtype=float) - np.asarray(q_pdf, dtype=float)) ** 2)))


def tv_distance(p_pdf: np.ndarray, q_pdf: np.ndarray) -> float:
    return float(0.5 * np.sum(np.abs(np.asarray(p_pdf, dtype=float) - np.asarray(q_pdf, dtype=float))) * DTH)


def circ_moments(pdf: np.ndarray) -> tuple[float, float]:
    q = np.asarray(pdf, dtype=float) * DTH
    return float(np.sum(q * np.cos(TH_CENTERS))), float(np.sum(q * np.cos(2.0 * TH_CENTERS)))


def _fmt_diam(d_um: float) -> str:
    if abs(d_um - 5.0) < 0.05:
        return "5.0"
    if abs(d_um - 20.0) < 0.5:
        return "20"
    return f"{d_um:.2f}"


def load_paired_particle_histograms():
    """Load cleansed per-particle histograms P_cargo(theta_pt) paired 1-to-1 with K_emp(phi)."""
    with open(PT_CACHE, "rb") as f:
        df_pt = pd.DataFrame(pickle.load(f))
    df_pt = df_pt[~df_pt["exp_dir"].astype(str).apply(is_excluded_experiment)].copy()
    df_pt = df_pt[
        ~df_pt.apply(lambda r: is_excluded_particle(str(r["exp_dir"]), r["particle_id"]), axis=1)
    ].copy()

    with open(INST_CACHE, "rb") as f:
        df_inst = pickle.load(f)
    df_inst = df_inst[~df_inst["exp_dir"].astype(str).apply(is_excluded_experiment)].copy()
    df_inst = df_inst[
        ~df_inst.apply(lambda r: is_excluded_particle(str(r["exp_dir"]), r["particle"]), axis=1)
    ].copy()

    phi_all = wrap_angle(
        np.arctan2(df_inst["cargo_dy"].to_numpy(float), df_inst["cargo_dx"].to_numpy(float))
        - np.arctan2(df_inst["flow_v"].to_numpy(float), df_inst["flow_u"].to_numpy(float))
    )
    df_inst["phi_rad"] = phi_all

    # Build (exp_dir, particle_id) -> 36-bin K_emp histogram mapping
    k_hist_map: dict[tuple[str, str], np.ndarray] = {}
    for (exp_dir, pid), grp in df_inst.groupby(["exp_dir", "particle"]):
        hk, _ = np.histogram(grp["phi_rad"].to_numpy(float), bins=BINS_TH)
        hk_f = hk.astype(float)
        k_hist_map[(str(exp_dir), str(pid))] = hk_f
        k_hist_map[(str(exp_dir), f"{exp_dir}_{pid}")] = hk_f

    paired_by_bead = {}
    for bname, diam_um, color, marker in BEADS_META:
        sub = df_pt[df_pt["bead_name"] == bname].sort_values(["exp_dir", "particle_id"]).reset_index(drop=True)
        ht_obs_list = []
        ht_k_list = []
        for _, r in sub.iterrows():
            key = (str(r["exp_dir"]), str(r["particle_id"]))
            if key not in k_hist_map:
                raise KeyError(f"Unmatched particle in contrast_inst_cache: {key}")
            ht_obs_list.append(np.asarray(r["hist_th"], dtype=float))
            ht_k_list.append(k_hist_map[key])

        rc_vals = sub["rc_over_xi"].to_numpy(float)
        n_p = len(sub)
        paired_by_bead[bname] = {
            "bead_name": bname,
            "diameter_um": float(diam_um),
            "color": color,
            "marker": marker,
            "n_particles": n_p,
            "rc_over_xi": float(np.mean(rc_vals)),
            "rc_over_xi_sem": float(np.std(rc_vals, ddof=1) / np.sqrt(n_p)) if n_p > 1 else 0.0,
            "ht_obs_arr": np.vstack(ht_obs_list),
            "ht_k_arr": np.vstack(ht_k_list),
        }
    return paired_by_bead


def main():
    paired = load_paired_particle_histograms()
    with open(MT_B36_CACHE, "rb") as f:
        mt_dict = pickle.load(f)

    ht_k0_arr = paired["beads06um"]["ht_k_arr"]
    n_p0 = len(ht_k0_arr)
    q_k0_tot = ht_k0_arr.sum(axis=0)
    q_k0_tot = q_k0_tot / np.sum(q_k0_tot)

    rng = np.random.default_rng(42)
    summary_rows = []
    curve_rows = []

    print("=== Empirical Circular Convolution Verification: P_cargo ?= K_emp * P_MT (B=36) ===")
    header = (
        f"{'bead':9s} | {'D_obs':7s} {'D_sz':7s} {'D_06':7s} {'D_MT':7s} | "
        f"{'KL(o||sz)':9s} {'KL(o||06)':9s} | {'RMSE_sz':7s} {'RMSE_06':7s} | "
        f"{'m1_o':6s} {'m1_sz':6s} {'m1_06':6s}"
    )
    print(header)
    print("-" * len(header))

    for bname, diam_um, color, marker in BEADS_META:
        info = paired[bname]
        ht_obs_arr = info["ht_obs_arr"]
        ht_k_arr = info["ht_k_arr"]
        n_p = info["n_particles"]

        h_obs = ht_obs_arr.sum(axis=0)
        q_obs = h_obs / np.sum(h_obs)
        pdf_obs = q_obs / DTH

        h_k = ht_k_arr.sum(axis=0)
        q_k = h_k / np.sum(h_k)
        pdf_k = q_k / DTH

        h_mt = np.asarray(mt_dict[bname]["hist_mt"], dtype=float)
        q_mt = h_mt / np.sum(h_mt)
        pdf_mt = q_mt / DTH

        pdf_conv_sz = circ_conv_diff_b36(q_k, q_mt)
        pdf_conv_06 = circ_conv_diff_b36(q_k0_tot, q_mt)
        pdf_box_sz = circ_conv_diff_box(q_k, q_mt)

        # Point estimates
        d_obs = kl_vs_iso(pdf_obs)
        d_sz = kl_vs_iso(pdf_conv_sz)
        d_06 = kl_vs_iso(pdf_conv_06)
        d_mt = kl_vs_iso(pdf_mt)
        d_k = kl_vs_iso(pdf_k)

        kl_o_sz = kl_div(pdf_obs, pdf_conv_sz)
        kl_o_06 = kl_div(pdf_obs, pdf_conv_06)
        js_o_sz = js_div(pdf_obs, pdf_conv_sz)
        js_o_06 = js_div(pdf_obs, pdf_conv_06)
        rmse_o_sz = rmse_pdf(pdf_obs, pdf_conv_sz)
        rmse_o_06 = rmse_pdf(pdf_obs, pdf_conv_06)
        tv_o_sz = tv_distance(pdf_obs, pdf_conv_sz)
        tv_o_06 = tv_distance(pdf_obs, pdf_conv_06)

        m1_obs, m2_obs = circ_moments(pdf_obs)
        m1_sz, m2_sz = circ_moments(pdf_conv_sz)
        m1_06, m2_06 = circ_moments(pdf_conv_06)
        m1_k, m2_k = circ_moments(pdf_k)
        m1_mt, m2_mt = circ_moments(pdf_mt)

        # Paired particle-cluster bootstrap
        boot_pdf_obs = np.empty((B_BOOT, B_BINS), dtype=float)
        boot_pdf_k = np.empty((B_BOOT, B_BINS), dtype=float)
        boot_pdf_sz = np.empty((B_BOOT, B_BINS), dtype=float)
        boot_pdf_06 = np.empty((B_BOOT, B_BINS), dtype=float)

        metrics_boot = {k: np.empty(B_BOOT, dtype=float) for k in [
            "D_KL_obs", "D_KL_conv_size", "D_KL_conv_06um", "D_KL_K_emp",
            "KL_obs_vs_conv_size", "KL_obs_vs_conv_06um",
            "JS_obs_vs_conv_size", "JS_obs_vs_conv_06um",
            "RMSE_obs_vs_conv_size", "RMSE_obs_vs_conv_06um",
            "TV_obs_vs_conv_size", "TV_obs_vs_conv_06um",
            "m1_obs", "m1_conv_size", "m1_conv_06um", "m1_K_emp",
            "m2_obs", "m2_conv_size", "m2_conv_06um", "m2_K_emp",
        ]}

        for bi in range(B_BOOT):
            idx = rng.integers(0, n_p, size=n_p)
            idx0 = idx if bname == "beads06um" else rng.integers(0, n_p0, size=n_p0)

            hb_obs = ht_obs_arr[idx].sum(axis=0)
            hb_k = ht_k_arr[idx].sum(axis=0)
            hb_k0 = ht_k0_arr[idx0].sum(axis=0)

            qb_obs = hb_obs / np.sum(hb_obs)
            qb_k = hb_k / np.sum(hb_k)
            qb_k0 = hb_k0 / np.sum(hb_k0)

            pb_obs = qb_obs / DTH
            pb_k = qb_k / DTH
            pb_sz = circ_conv_diff_b36(qb_k, q_mt)
            pb_06 = circ_conv_diff_b36(qb_k0, q_mt)

            boot_pdf_obs[bi] = pb_obs
            boot_pdf_k[bi] = pb_k
            boot_pdf_sz[bi] = pb_sz
            boot_pdf_06[bi] = pb_06

            metrics_boot["D_KL_obs"][bi] = kl_vs_iso(pb_obs)
            metrics_boot["D_KL_conv_size"][bi] = kl_vs_iso(pb_sz)
            metrics_boot["D_KL_conv_06um"][bi] = kl_vs_iso(pb_06)
            metrics_boot["D_KL_K_emp"][bi] = kl_vs_iso(pb_k)

            metrics_boot["KL_obs_vs_conv_size"][bi] = kl_div(pb_obs, pb_sz)
            metrics_boot["KL_obs_vs_conv_06um"][bi] = kl_div(pb_obs, pb_06)
            metrics_boot["JS_obs_vs_conv_size"][bi] = js_div(pb_obs, pb_sz)
            metrics_boot["JS_obs_vs_conv_06um"][bi] = js_div(pb_obs, pb_06)
            metrics_boot["RMSE_obs_vs_conv_size"][bi] = rmse_pdf(pb_obs, pb_sz)
            metrics_boot["RMSE_obs_vs_conv_06um"][bi] = rmse_pdf(pb_obs, pb_06)
            metrics_boot["TV_obs_vs_conv_size"][bi] = tv_distance(pb_obs, pb_sz)
            metrics_boot["TV_obs_vs_conv_06um"][bi] = tv_distance(pb_obs, pb_06)

            metrics_boot["m1_obs"][bi], metrics_boot["m2_obs"][bi] = circ_moments(pb_obs)
            metrics_boot["m1_conv_size"][bi], metrics_boot["m2_conv_size"][bi] = circ_moments(pb_sz)
            metrics_boot["m1_conv_06um"][bi], metrics_boot["m2_conv_06um"][bi] = circ_moments(pb_06)
            metrics_boot["m1_K_emp"][bi], metrics_boot["m2_K_emp"][bi] = circ_moments(pb_k)

        box_diff = rmse_pdf(pdf_conv_sz, pdf_box_sz)
        print(
            f"{bname:9s} | {d_obs:7.4f} {d_sz:7.4f} {d_06:7.4f} {d_mt:7.4f} | "
            f"{kl_o_sz:9.5f} {kl_o_06:9.5f} | {rmse_o_sz:7.4f} {rmse_o_06:7.4f} | "
            f"{m1_obs:6.3f} {m1_sz:6.3f} {m1_06:6.3f}  (box_rmse={box_diff:.4f})"
        )

        row_sum = {
            "bead_name": bname,
            "diameter_um": float(diam_um),
            "rc_over_xi": info["rc_over_xi"],
            "rc_over_xi_sem": info["rc_over_xi_sem"],
            "n_particles": n_p,
            "n_frames": int(len(mt_dict[bname]["exp_dmt"])) if False else int(sum(1 for _ in range(0))),
            "D_KL_obs": d_obs,
            "D_KL_conv_size": d_sz,
            "D_KL_conv_06um": d_06,
            "D_KL_mt": d_mt,
            "D_KL_K_emp": d_k,
            "KL_obs_vs_conv_size": kl_o_sz,
            "KL_obs_vs_conv_06um": kl_o_06,
            "JS_obs_vs_conv_size": js_o_sz,
            "JS_obs_vs_conv_06um": js_o_06,
            "RMSE_obs_vs_conv_size": rmse_o_sz,
            "RMSE_obs_vs_conv_06um": rmse_o_06,
            "TV_obs_vs_conv_size": tv_o_sz,
            "TV_obs_vs_conv_06um": tv_o_06,
            "m1_obs": m1_obs,
            "m1_conv_size": m1_sz,
            "m1_conv_06um": m1_06,
            "m1_K_emp": m1_k,
            "m1_mt": m1_mt,
            "m2_obs": m2_obs,
            "m2_conv_size": m2_sz,
            "m2_conv_06um": m2_06,
            "m2_K_emp": m2_k,
            "m2_mt": m2_mt,
        }
        del row_sum["n_frames"]
        for k, arr in metrics_boot.items():
            row_sum[f"{k}_ci_low"] = float(np.percentile(arr, 2.5))
            row_sum[f"{k}_ci_high"] = float(np.percentile(arr, 97.5))
        summary_rows.append(row_sum)

        obs_lo, obs_hi = np.percentile(boot_pdf_obs, [2.5, 97.5], axis=0)
        k_lo, k_hi = np.percentile(boot_pdf_k, [2.5, 97.5], axis=0)
        sz_lo, sz_hi = np.percentile(boot_pdf_sz, [2.5, 97.5], axis=0)
        c06_lo, c06_hi = np.percentile(boot_pdf_06, [2.5, 97.5], axis=0)

        for k_bin in range(B_BINS):
            curve_rows.append({
                "bead_name": bname,
                "diameter_um": float(diam_um),
                "rc_over_xi": info["rc_over_xi"],
                "bin_idx": int(k_bin),
                "theta_rad": float(TH_CENTERS[k_bin]),
                "theta_deg": float(np.degrees(TH_CENTERS[k_bin])),
                "dtheta_rad": DTH,
                "p_iso": P_ISO,
                "pdf_cargo": float(pdf_obs[k_bin]),
                "pdf_cargo_ci_low": float(obs_lo[k_bin]),
                "pdf_cargo_ci_high": float(obs_hi[k_bin]),
                "pdf_K_emp": float(pdf_k[k_bin]),
                "pdf_K_emp_ci_low": float(k_lo[k_bin]),
                "pdf_K_emp_ci_high": float(k_hi[k_bin]),
                "pdf_mt": float(pdf_mt[k_bin]),
                "pdf_conv_size": float(pdf_conv_sz[k_bin]),
                "pdf_conv_size_ci_low": float(sz_lo[k_bin]),
                "pdf_conv_size_ci_high": float(sz_hi[k_bin]),
                "pdf_conv_06um": float(pdf_conv_06[k_bin]),
                "pdf_conv_06um_ci_low": float(c06_lo[k_bin]),
                "pdf_conv_06um_ci_high": float(c06_hi[k_bin]),
            })

    df_summary = pd.DataFrame(summary_rows).sort_values("rc_over_xi").reset_index(drop=True)
    df_curves = pd.DataFrame(curve_rows)

    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        p_sum = out_dir / "empirical_convolution_summary.csv"
        p_cur = out_dir / "empirical_convolution_curves_B36.csv"
        df_summary.to_csv(p_sum, index=False)
        df_curves.to_csv(p_cur, index=False)
        print(f"Saved: {p_sum}")
        print(f"Saved: {p_cur}")

    plot_6panels(df_curves, df_summary)
    plot_summary_vs_rc_xi(df_summary)


def plot_6panels(df_curves: pd.DataFrame, df_summary: pd.DataFrame):
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8), sharex=True, sharey=True)
    order = ["beads06um", "beads1um", "beads3um", "beads5um", "beads7um", "beads20um"]
    meta_map = {b: (d, col, m) for b, d, col, m in BEADS_META}
    sum_map = df_summary.set_index("bead_name")

    for idx, (ax, bname) in enumerate(zip(axes.flat, order)):
        d_um, col, marker = meta_map[bname]
        sub = df_curves[df_curves["bead_name"] == bname].sort_values("theta_rad")
        x = sub["theta_rad"].to_numpy(float)

        ax.axhline(P_ISO, color="#777777", linestyle=":", lw=1.0, label=r"Uniform $1/(2\pi)$")
        ax.fill_between(
            x,
            sub["pdf_cargo_ci_low"].to_numpy(float),
            sub["pdf_cargo_ci_high"].to_numpy(float),
            color=col,
            alpha=0.18,
            edgecolor="none",
        )
        ax.plot(
            x, sub["pdf_cargo"].to_numpy(float),
            marker=marker, markersize=3.2, markeredgecolor="#222222", markeredgewidth=0.6,
            color=col, lw=1.3, label=r"$P_{\mathrm{cargo}}(\theta_{\mathrm{pt}})$ (Obs.)",
        )
        ax.plot(
            x, sub["pdf_conv_size"].to_numpy(float),
            linestyle="--", color="#111827", lw=1.5,
            label=r"$K_{\mathrm{emp}}(R_c) * \widetilde{P}_{\mathrm{MT}}$",
        )
        ax.plot(
            x, sub["pdf_conv_06um"].to_numpy(float),
            linestyle="-.", color="#EA580C", lw=1.3,
            label=r"$K_{\mathrm{emp}}(0.63\,\mu\mathrm{m}) * \widetilde{P}_{\mathrm{MT}}$",
        )

        kl_sz = float(sum_map.loc[bname, "KL_obs_vs_conv_size"])
        kl_06 = float(sum_map.loc[bname, "KL_obs_vs_conv_06um"])
        rc_xi = float(sum_map.loc[bname, "rc_over_xi"])
        ax.set_title(
            rf"{_fmt_diam(d_um)} $\mu$m ($R_c/\xi={rc_xi:.2f}$)" + "\n"
            + rf"$D_{{\mathrm{{KL}}}}(P_{{\mathrm{{obs}}}}\parallel P_{{*R_c}})={kl_sz:.4f}$, "
            + rf"$P_{{*0.63}}={kl_06:.4f}$",
            fontsize=8.5,
        )
        ax.set_xlim(-np.pi, np.pi)
        ax.set_ylim(0.0, 0.72)
        ax.set_xticks([-np.pi, -0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi])
        ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx // 3 == 1:
            ax.set_xlabel(r"Relative angle $\theta_{\mathrm{pt}} = \theta_{\mathbf{v}} - \theta_{\mathbf{u}}$ [rad]")
        if idx % 3 == 0:
            ax.set_ylabel(r"Probability density [$\mathrm{rad}^{-1}$]")
        if idx == 0:
            ax.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.88)

    fig.tight_layout()
    for out_dir in OUT_DIRS:
        for ext in ("png", "svg"):
            fig.savefig(out_dir / f"empirical_convolution_6panels.{ext}", dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_summary_vs_rc_xi(df_summary: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    x = df_summary["rc_over_xi"].to_numpy(float)

    for ax in (ax1, ax2):
        ax.axvline(1.0, color="#555555", linestyle="-.", alpha=0.7, label=r"$R_c / \xi = 1$")
        ax.axhline(0.0, color="#888888", linestyle="-", alpha=0.5)
        ax.set_xscale("log")
        ax.set_xlim(0.045, 3.6)
        ax.set_xlabel(r"Dimensionless Cargo Radius $R_c / \xi$")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Left: D_KL vs isotropic uniform
    specs_left = [
        ("D_KL_obs", "o", "-", "#882255", r"$P_{\mathrm{cargo}}$ (Observed)"),
        ("D_KL_conv_size", "s", "--", "#111827", r"$K_{\mathrm{emp}}(R_c) * \widetilde{P}_{\mathrm{MT}}$"),
        ("D_KL_conv_06um", "^", "-.", "#EA580C", r"$K_{\mathrm{emp}}(0.63\,\mu\mathrm{m}) * \widetilde{P}_{\mathrm{MT}}$"),
    ]
    for col, marker, ls, color, label in specs_left:
        y = df_summary[col].to_numpy(float)
        lo = df_summary[f"{col}_ci_low"].to_numpy(float)
        hi = df_summary[f"{col}_ci_high"].to_numpy(float)
        yerr = [np.maximum(y - lo, 0.0), np.maximum(hi - y, 0.0)]
        ax1.errorbar(
            x, y, yerr=yerr, fmt=f"{marker}{ls}", color=color, ecolor=color,
            markersize=4.5, capsize=2.5, label=label, zorder=4,
        )
    ax1.set_ylim(-0.01, 0.28)
    ax1.set_ylabel(r"KL Divergence vs Uniform $D_{\mathrm{KL}}$ [nats]")
    ax1.set_title("Information Content: Observed vs Empirical Convolution")
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.88)

    # Right: Residual divergence KL(P_cargo || P_conv)
    specs_right = [
        ("KL_obs_vs_conv_size", "s", "--", "#111827", r"$D_{\mathrm{KL}}(P_{\mathrm{cargo}} \parallel K_{\mathrm{emp}}(R_c)*\widetilde{P}_{\mathrm{MT}})$"),
        ("KL_obs_vs_conv_06um", "^", "-.", "#EA580C", r"$D_{\mathrm{KL}}(P_{\mathrm{cargo}} \parallel K_{\mathrm{emp}}(0.63)*\widetilde{P}_{\mathrm{MT}})$"),
    ]
    for col, marker, ls, color, label in specs_right:
        y = df_summary[col].to_numpy(float)
        lo = df_summary[f"{col}_ci_low"].to_numpy(float)
        hi = df_summary[f"{col}_ci_high"].to_numpy(float)
        yerr = [np.maximum(y - lo, 0.0), np.maximum(hi - y, 0.0)]
        ax2.errorbar(
            x, y, yerr=yerr, fmt=f"{marker}{ls}", color=color, ecolor=color,
            markersize=4.5, capsize=2.5, label=label, zorder=4,
        )
    ax2.set_ylim(-0.003, 0.065)
    ax2.set_ylabel(r"Convolution Mismatch $D_{\mathrm{KL}}(P_{\mathrm{cargo}} \parallel P_{\mathrm{conv}})$ [nats]")
    ax2.set_title("Deviation from Empirical Linear Convolution")
    ax2.legend(loc="upper left", fontsize=8, framealpha=0.88)

    fig.tight_layout()
    for out_dir in OUT_DIRS:
        for ext in ("png", "svg"):
            fig.savefig(out_dir / f"empirical_convolution_summary_vs_rc_xi.{ext}", dpi=250, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
