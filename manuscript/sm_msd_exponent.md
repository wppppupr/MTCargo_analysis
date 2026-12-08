# Supplementary Material: Sample Statistics and Determination of Super-Domain Diffusion Exponents

## S1. Summary of Sample Sizes, Dimensionless Scales, and Super-Domain MSD Exponents

**Table S1.** Cargo dimensions, sample sizes, dimensionless fitting windows, and super-domain anomalous diffusion exponents $\alpha_{\mathrm{WLS}}$. Values of $R_c/\xi$ are reported as $\mathrm{mean} \pm \mathrm{SEM}$ across active-cargo trajectories/frames matching `data_processing_inequality_summary.csv`. Sample sizes list the number of independent experiment dates (flow-cell sessions), independent fields of view (FOVs / movies), active trajectories $N$ entering the dimensionless MSD ensemble (`n_active_particles` peak $N_{\max}$), and trajectories $N_{\mathrm{fit}}$ contributing to the super-domain fitting window (`alpha_superdomain_vs_delta_u_prop_summary.csv`). Super-domain exponents $\alpha_{\mathrm{WLS}}$ are reported with particle-cluster bootstrap standard errors ($\mathrm{SEM}$) and $95\%$ percentile confidence intervals ($B = 1000$ resamples).

| Diameter $2R_c$ [$\mu\mathrm{m}$] | Dimensionless radius $R_c/\xi$ ($\mathrm{mean} \pm \mathrm{SEM}$) | Experiments (dates / FOVs) | Active trajectories $N$ ($N_{\mathrm{fit}}$) | Fitting window $[\tilde{t}_{\min}, \tilde{t}_{\max}]$ ($n_{\mathrm{bins}}$) | Super-domain exponent $\alpha_{\mathrm{WLS}} \pm \mathrm{SEM}$ | 95% Bootstrap CI |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.63 | $0.074 \pm 0.001$ | 1 / 4 | 13 (13) | $[2.36,\ 45.07]$ (19) | $1.74 \pm 0.24$ | $[1.04,\ 1.93]$ |
| 1.18 | $0.145 \pm 0.003$ | 1 / 3 | 12 (12) | $[2.36,\ 53.10]$ (20) | $1.38 \pm 0.13$ | $[1.07,\ 1.56]$ |
| 3.37 | $0.353 \pm 0.005$ | 1 / 4 | 13 (13) | $[4.54,\ 73.70]$ (18) | $1.17 \pm 0.15$ | $[0.79,\ 1.32]$ |
| 5.00 | $0.673 \pm 0.011$ | 1 / 4 | 12 (11) | $[3.85,\ 32.47]$ (14) | $1.17 \pm 0.11$ | $[0.87,\ 1.32]$ |
| 7.24 | $0.536 \pm 0.005$ | 1 / 3 | 12 (11) | $[7.42,\ 45.07]$ (12) | $0.82 \pm 0.21$ | $[0.34,\ 1.15]$ |
| 20.0 | $2.172 \pm 0.364$ | 1 / 3 | 3 (3) | $[8.75,\ 73.70]$ (14) | $1.00 \pm 0.30$ | $[0.15,\ 1.11]$ |
| **Total** | — | **6 / 21** | **65 (63)** | — | — | — |

**Notes on Table S1:**
- **Quality-control exclusions:** Following the unified cleansing protocol (`libs/experiment_cutoff.py`), one aberrant FOV (`beads1um_crop`, where trajectories were uncorrelated with the underlying microtubule flow and exhibited spuriously large $\xi$) and one individual particle (`beads1um001_crop`, particle 7, showing unphysical optical-flow spikes) were excluded across all analyses. After photobleaching/deactivation frame cutoffs and trajectory selection, $21$ FOVs and $65$ active cargo trajectories remain in the MSD ensemble.
- **Difference between $N$ and $N_{\mathrm{fit}}$:** For $2R_c = 5.00\ \mu\mathrm{m}$ and $7.24\ \mu\mathrm{m}$, one short trajectory did not span into the super-domain lag window $[\tilde{t}_{\min}, \tilde{t}_{\max}]$, yielding $N_{\mathrm{fit}} = 11$ out of $N = 12$ trajectories. (Note that in per-point orientational analyses such as `data_processing_inequality_summary.csv`, `beads5um003` particle 4 is additionally retained at $N = 13$ for $5.00\ \mu\mathrm{m}$, whereas the MSD ensemble comprises $65$ trajectories.)
- **Flow-cell replicates vs. FOVs (【要確認】):** In the data directory hierarchy, each particle diameter was imaged across $3\text{–}4$ distinct FOVs on a single experimental date ($1$ date folder per diameter). If multiple independent flow cells were prepared within the same experimental day, update the "Experiments (dates / FOVs)" column with the physical flow-cell count prior to submission.
- **Size-ratio inversion between $5.00$ and $7.24\ \mu\mathrm{m}$:** Because the background microtubule correlation length $\xi$ is shorter in the $5.00\ \mu\mathrm{m}$ assays ($\xi = 3.73 \pm 0.23\ \mu\mathrm{m}$) than in the $7.24\ \mu\mathrm{m}$ assays ($\xi = 6.66 \pm 0.29\ \mu\mathrm{m}$), the dimensionless cargo radius $R_c/\xi$ is larger for $5.00\ \mu\mathrm{m}$ ($0.673$) than for $7.24\ \mu\mathrm{m}$ ($0.536$).

---

## S2. Determination of the Super-Domain MSD Exponent $\alpha_{\mathrm{WLS}}$

### S2.1. Trajectory Filtering and Frame-Cutoff Quality Control

Particle trajectories tracked at $\Delta t_0 = 4\ \mathrm{s}/\mathrm{frame}$ ($0.11\ \mu\mathrm{m}/\mathrm{pixel}$) were subjected to a two-stage quality-control pipeline implemented in `analysis/calc_msd.py` and `libs/experiment_cutoff.py`:
1. **Photobleaching and activity-decay cutoff:** To prevent late-stage GFP photobleaching and optical-flow artifacts from distorting long-lag statistics, each movie was truncated at a pre-verified stable frame upper bound `cutoff_frame` (e.g., frames $450\text{–}750$ for long recordings; `DEFAULT_EXPERIMENT_CUTOFFS`).
2. **Active-cargo selection:** Only active cargo trajectories satisfying all strict criteria (`load_strict_active_particles`) were retained: (i) minimum trajectory duration of $\ge 5$ frames, (ii) single-particle power-law MSD exponent $\alpha_i > 0.5$ over accessible lags, (iii) $\ge 10$ valid cargo–microtubule interaction frames, and (iv) valid surrounding optical-flow coverage without tracking or flow anomalies.

---

### S2.2. Time-Varying Nondimensionalization of Lag Time and Displacement

Because both the asymptotic background microtubule flow speed $u_\infty(t)$ and the spatial orientation correlation length $\xi(t)$ can drift slowly over long recordings, comparing transport across movies requires mapping each trajectory into local dimensionless coordinates driven by the instantaneous active-carpet scales $(u_\infty(t), \xi(t))$ (`concat_pooled_particles_dimensionless_MSD`).

For each video, $u_\infty(t)$ was obtained from frame-resolved far-field flow profiles (`cargo_flow_profile_extended_cache.pkl`), and $\xi(t)$ was evaluated in $200$-frame windows (`xi_time_window_cache_w200.pkl`) and linearly interpolated to each trajectory frame $t_k = k\,\Delta t_0$ (with positive clipping $u_\infty, \xi \ge 10^{-6}$). Defining the instantaneous relaxation rate $\gamma(t) = u_\infty(t)/\xi(t)$, the cumulative dimensionless time $\tilde{t}(t_k)$ and cumulative correlation length integral $\Xi(t_k)$ were computed by trapezoidal integration:

$$
\tilde{t}(t_k) = \int_0^{t_k} \frac{u_\infty(t')}{\xi(t')}\,\mathrm{d}t', \qquad
\Xi(t_k) = \int_0^{t_k} \xi(t')\,\mathrm{d}t'.
$$

For each discrete frame lag $\tau \ge 1$ within trajectory $i$, all valid frame pairs $(t_{k}, t_{k+\tau})$ yield a lag-specific dimensionless lag time $\Delta \tilde{t}_{i,\tau}$, a path-averaged correlation length $\bar{\xi}_{i,\tau}$, and a dimensionless squared displacement $\widetilde{\mathrm{MSD}}_{i,\tau}$:

$$
\Delta \tilde{t}_{i,\tau} = \left\langle \tilde{t}(t_{k+\tau}) - \tilde{t}(t_k) \right\rangle_k, \qquad
\bar{\xi}_{k,\tau} = \frac{\Xi(t_{k+\tau}) - \Xi(t_k)}{t_{k+\tau} - t_k}, \qquad
\widetilde{\mathrm{MSD}}_{i,\tau} = \left\langle \frac{|\mathbf{r}_i(t_{k+\tau}) - \mathbf{r}_i(t_k)|^2}{\bar{\xi}_{k,\tau}^2} \right\rangle_k.
$$

Each single-trajectory curve $\widetilde{\mathrm{MSD}}_i(\Delta\tilde{t})$ was then interpolated in $\log_{10}\text{–}\log_{10}$ space onto a common $45$-bin geometric time grid defined by the bin centers of `np.geomspace(0.05, 80.0, 46)`, strictly restricted to the trajectory's observed domain $[\min_\tau \Delta\tilde{t}_{i,\tau},\ \max_\tau \Delta\tilde{t}_{i,\tau}]$ with **no extrapolation** outside recorded track durations.

---

### S2.3. Ensemble Averaging and Objective Super-Domain Fitting Window

At each grid point $\tilde{t}_m$ supported by at least $N(\tilde{t}_m) \ge 2$ active trajectories, the ensemble mean dimensionless MSD is

$$
\left\langle \widetilde{\mathrm{MSD}}(\tilde{t}_m) \right\rangle = \frac{1}{N(\tilde{t}_m)} \sum_{i=1}^{N(\tilde{t}_m)} \widetilde{\mathrm{MSD}}_i(\tilde{t}_m),
$$

and its uncertainty $\sigma_{\mathrm{boot}}(\tilde{t}_m)$ (`boot_sem_msd_tilde` in `msd_dimensionless_summary.csv`) is estimated as the standard deviation across $B = 1000$ particle-level bootstrap resamples.

To isolate long-time transport across multiple correlation domains without arbitrary visual selection of fitting bounds or long-lag attrition artifacts, the fitting window $\{\tilde{t}_m\}$ for each cargo size was determined by two **objective criteria** (`analysis/calc_alpha_superdomain.py` / `analysis/calc_alpha_vs_delta_u_prop.py`):

1. **Super-domain onset condition:**
   $$\left\langle \widetilde{\mathrm{MSD}}(\tilde{t}_m) \right\rangle \ge 1.0,$$
   ensuring that the root-mean-square cargo displacement exceeds the microtubule orientation correlation length ($\sqrt{\mathrm{MSD}} \ge \xi$).
2. **Attrition-bias safeguard:**
   $$N(\tilde{t}_m) \ge 0.5\,N_{\max},$$
   where $N_{\max} = \max_m N(\tilde{t}_m)$ is the peak active trajectory count for that particle size, preventing short-track dropout from biasing long-lag ensemble averages toward atypically persistent particles.

---

### S2.4. Inverse-Variance Weighted Least Squares Regression and Particle-Cluster Bootstrap

Within the selected window $\{\tilde{t}_m\}$, the super-domain anomalous diffusion exponent $\alpha_{\mathrm{WLS}}$ is defined by the power-law scaling

$$
\left\langle \widetilde{\mathrm{MSD}}(\tilde{t}_m) \right\rangle \propto \tilde{t}_m^{\,\alpha_{\mathrm{WLS}}},
$$

estimated by inverse-variance weighted least squares (WLS) regression in $\log_{10}\text{–}\log_{10}$ space:

$$
(\hat{\alpha}_{\mathrm{WLS}}, \hat{b}) = \arg\min_{\alpha,\, b} \sum_{m \in \mathcal{W}} w_m^2 \left[ \log_{10}\!\left\langle \widetilde{\mathrm{MSD}}(\tilde{t}_m) \right\rangle - \left(\alpha \log_{10}\tilde{t}_m + b\right) \right]^2.
$$

By first-order error propagation from linear to $\log_{10}$ space, the standard error of $\log_{10}\langle \widetilde{\mathrm{MSD}}(\tilde{t}_m)\rangle$ is

$$
\sigma_{y,m} = \frac{\sigma_{\mathrm{boot}}(\tilde{t}_m)}{\left\langle \widetilde{\mathrm{MSD}}(\tilde{t}_m) \right\rangle \ln 10}, \qquad
w_m = \frac{1}{\max(\sigma_{y,m},\ 10^{-6})},
$$

so high-precision bins supported by many trajectories carry proportionally greater weight than noisy long-lag bins near the $0.5\,N_{\max}$ boundary.

Because successive lag bins $\tilde{t}_m$ derived from the same trajectories are strongly correlated in time, formal OLS/WLS regression standard errors underestimate parameter uncertainty. Therefore, the uncertainty on $\alpha_{\mathrm{WLS}}$ is quantified via **particle-cluster bootstrap resampling** ($B = 1000$ iterations, fixed seed $42$):
- In each bootstrap replicate $b \in \{1,\dots,B\}$, $N_{\mathrm{fit}}$ trajectories are drawn **with replacement at the whole-trajectory level** from the particle-by-lag matrix $\widetilde{\mathrm{MSD}}_i(\tilde{t}_m)$, preserving all intra-trajectory temporal correlations across lags.
- For every replicate, the ensemble curve $\langle \widetilde{\mathrm{MSD}}^{(b)}(\tilde{t}_m)\rangle$ is recomputed across bins with $\ge 2$ valid resampled trajectories and refitted using the fixed WLS weights $\{w_m\}$ to obtain $\alpha^{(b)}$.
- From the resulting bootstrap distribution $\{\alpha^{(b)}\}_{b=1}^{B}$, we report the standard error $\mathrm{SEM} = \mathrm{SD}(\{\alpha^{(b)}\})$ and the $95\%$ confidence interval defined by the $2.5$th and $97.5$th percentiles.

---

## S3. Physical Summary of the Super-Domain Crossover

The WLS exponents in **Table S1** demonstrate a quantitative transition around $R_c / \xi \approx 0.28$:
- For small cargos ($2R_c = 0.63\ \mu\mathrm{m}$ and $1.18\ \mu\mathrm{m}$; $R_c/\xi = 0.074$ and $0.145$), superdiffusive transport persists even beyond the background correlation length ($\alpha_{\mathrm{WLS}} = 1.74 \pm 0.24$ and $1.38 \pm 0.13$, with $95\%$ CIs bounded strictly above $1.0$), reflecting sustained directional persistence across multiple domains.
- Once $R_c/\xi > 0.28$ ($3.37\text{–}20.0\ \mu\mathrm{m}$), the super-domain exponent collapses onto the diffusive regime ($\alpha_{\mathrm{WLS}} \approx 0.82\text{–}1.17$, all $95\%$ CIs spanning $\alpha = 1.0$). For $2R_c = 20.0\ \mu\mathrm{m}$, the large uncertainty ($[0.15,\ 1.11]$) reflects the small number of tracked particles ($N = 3$).
