from __future__ import annotations
from typing import Dict, List, Optional, Tuple, Sequence
import numpy as np
import arviz as az
import matplotlib.pyplot as plt

def _ensure_var_names(idata: az.InferenceData, default: Sequence[str]) -> List[str]:
    """Return list of variable names to plot; use defaults if present, else first few available."""
    present = list(idata.posterior.data_vars) # type: ignore
    return [v for v in default if v in present] or present[: min(6, len(present))]

def _text_box(ax, text: str, loc: str = "lower left"):
    """Add a semi-transparent text box to the given axes at specified location.ArithmeticError

    Args:
        ax: Matplotlib Axes to annotate.
        text: Text content.
        loc: One of "lower left", "lower right", "upper left", "upper right".

    Returns:
        The annotated Axes.
    """
    anchors = {"lower left": dict(x=0.02, y=0.02, ha="left", va="bottom"),
               "lower right": dict(x=0.98, y=0.02, ha="right", va="bottom"),
               "upper left": dict(x=0.02, y=0.98, ha="left", va="top"),
               "upper right": dict(x=0.98, y=0.98, ha="right", va="top")}
    kw = anchors.get(loc, anchors["lower left"])
    ax.text(kw["x"], kw["y"], text, transform=ax.transAxes, fontsize=9,
            ha=kw["ha"], va=kw["va"], bbox=dict(boxstyle="round,pad=0.35", alpha=0.15))
    return ax

def _hdi(x: np.ndarray, credible: float = 0.94) -> Tuple[float, float]:
    """Compute highest density interval for 1D array x at given credible level.

    Args:
        x: 1D array of posterior draws.
        credible: Credible mass for HDI (default 0.94).

    Returns:
        Tuple of (lower bound, upper bound) of HDI.
    """
    hdi = az.hdi(x, hdi_prob=credible)
    if np.ndim(hdi) > 1: 
        hdi = np.squeeze(hdi)
    return float(hdi[0]), float(hdi[1])

def _r2(x: np.ndarray, y: np.ndarray) -> float:
    """Compute R-squared between two 1D arrays.

    Args:
        x: 1D array of predictor values.
        y: 1D array of response values.

    Returns:
        R-squared value as float.
    """
    xm = x - x.mean()
    ym = y - y.mean()
    ss = (xm * ym).sum()**2 / ((xm**2).sum() * (ym**2).sum() + 1e-12)
    return float(ss)

# ---------------- Convergence & sampler health ----------------

def plot_trace(idata: az.InferenceData, var_names: Optional[List[str]] = None):
    """Plot trace plots with diagnostic annotation.

    Args:
        idata: InferenceData object with posterior samples.
        var_names: List of variable names to plot. If None, defaults to first few available.

    Returns:
        Matplotlib Figure with trace plots and annotations.
    """
    if var_names is None: 
        var_names = _ensure_var_names(idata, [])
    axes = az.plot_trace(idata, var_names=var_names, compact=False, backend="matplotlib")
    # axes can be ndarray-of-axes; annotate first pane
    if isinstance(axes, np.ndarray):
        fig = axes.ravel()[0].figure
        ax0 = axes.ravel()[0]
    else:
        fig = axes.figure
        ax0 = axes
    _text_box(ax0, "Trace should mix quickly with no trends.\nIf chains stick or drift, reconsider parametrization.")
    fig.suptitle("Trace Diagnostics", y=1.02)
    fig.tight_layout()
    return fig

def plot_autocorr(idata: az.InferenceData, var_name: str):
    """Plot autocorrelation for a given variable with diagnostic annotation. 

    Args:
        idata: InferenceData object with posterior samples.
        var_name: Name of the variable to plot autocorrelation for.

    Returns:
        Matplotlib Figure with autocorrelation plot and annotations.
    """
    fig, ax = plt.subplots(figsize=(7,4))
    az.plot_autocorr(idata, var_names=[var_name], ax=ax, backend="matplotlib")
    ax.set_title(f"Autocorrelation: {var_name}")
    _text_box(ax, "Faster decay to ~0 ⇒ more effective samples.\nSlow decay ⇒ consider longer chains / reparam.")
    return fig

def plot_rhat_ess(idata: az.InferenceData):
    """Plot R-hat and effective sample size (ESS) for all parameters with diagnostic annotation.

    Args:
        idata: InferenceData object with posterior samples.

    Returns:
        Matplotlib Figure with R-hat and ESS plot and annotations.
    """
    summary = az.summary(idata, var_names=list(idata.posterior.data_vars), round_to=2) # type: ignore
    vars_ = list(summary.index)
    rhat = summary["r_hat"].to_numpy()
    ess_bulk = summary["ess_bulk"].to_numpy()
    ess_tail = summary["ess_tail"].to_numpy()
    fig, ax = plt.subplots(figsize=(10, 0.5*len(vars_) + 2))
    y = np.arange(len(vars_))
    ax.hlines(y, 0, rhat, linewidth=2)
    ax.vlines(1.01, -1, len(vars_), linestyles="dashed")
    for yi, rh in zip(y, rhat): 
        ax.plot(rh, yi, marker="o")
    ax.set_yticks(y, vars_)
    ax.set_xlabel("R-hat")
    ax.set_title("R-hat (dashed line at 1.01). ESS shown as labels.")
    for yi, eb, et in zip(y, ess_bulk, ess_tail):
        ax.annotate(
            f"ESS(bulk)={int(eb)}, ESS(tail)={int(et)}", 
            (1.01, yi), # type: ignore
            xytext=(0.05, 0), 
            textcoords="offset points", 
            va="center"
        )
    _text_box(ax, "Target R-hat ≤ 1.01 for all params.\nLow ESS ⇒ strong autocorr; increase draws or reparam.")
    fig.tight_layout()
    return fig

def plot_divergences_pair(idata: az.InferenceData, x: str, y: str):
    """Custom scatter of posterior draws; x-marks indicate divergent transitions."""
    xarr = idata.posterior[x].values # type: ignore
    yarr = idata.posterior[y].values # type: ignore
    if xarr.ndim > 2: 
        xarr = xarr[..., 0]
    if yarr.ndim > 2: 
        yarr = yarr[..., 0]
    xflat = xarr.reshape(-1)
    yflat = yarr.reshape(-1)
    div = (
        idata.sample_stats["diverging"].values.reshape(-1).astype(bool) # type: ignore
        if "diverging" in idata.sample_stats # type: ignore
        else np.zeros_like(xflat, dtype=bool)
    )
    fig, ax = plt.subplots(figsize=(6,5))
    ax.scatter(xflat[~div], yflat[~div], s=10, alpha=0.6)
    if div.any(): 
        ax.scatter(xflat[div], yflat[div], s=20, marker="x")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"Draws: {x} vs {y} (x markers = divergences)")
    _text_box(ax, "Clusters of x-marks ⇒ problematic geometry near those values.\nTry non-centered parameterization or stronger priors.")
    return fig

def plot_energy_bfmi(idata: az.InferenceData):
    fig, ax = plt.subplots(figsize=(6,4))
    az.plot_energy(idata, kind="kde", ax=ax, backend="matplotlib")
    ax.set_title("HMC Energy Diagnostic")
    try:
        bfmi = az.bfmi(idata).mean().item()
        ax.annotate(f"BFMI≈{bfmi:.2f}", xy=(0.98, 0.92), xycoords="axes fraction", ha="right")
    except Exception: 
        pass
    _text_box(ax, "Poor overlap or low BFMI (<~0.3) ⇒ inefficient momentum resampling.\nConsider reparam or adapt.")
    return fig

# ---------------- Fit & calibration ----------------

def plot_prior_predictive(idata: az.InferenceData):
    fig, ax = plt.subplots(figsize=(7,4))
    try:
        az.plot_ppc(idata, group="prior", ax=ax, backend="matplotlib")
        ax.set_title("Prior Predictive Check")
        _text_box(ax, "Priors should generate plausible data before seeing y.\nImplausible ranges ⇒ rethink priors.")
    except Exception:
        ax.text(0.5, 0.5, "No prior predictive in idata", ha="center")
    return fig

def plot_posterior_predictive(idata: az.InferenceData):
    fig, ax = plt.subplots(figsize=(7,4))
    az.plot_ppc(idata, group="posterior", ax=ax, backend="matplotlib")
    ax.set_title("Posterior Predictive Check")
    _text_box(ax, "Replicated data should resemble observed.\nSystematic mismatch ⇒ model misspecification.")
    return fig

def _pav_monotone(x: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None):
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    if w is None: 
        w = np.ones_like(y, dtype=float)
    else: 
        w = w[order].astype(float)
    yhat = y.astype(float).copy()
    wsum = w.copy()
    i = 0
    while i < len(yhat) - 1:
        if yhat[i] <= yhat[i+1]: 
            i += 1
        else:
            j = i
            while j >= 0 and yhat[j] > yhat[j+1]:
                tot_w = wsum[j] + wsum[j+1]
                avg = (yhat[j]*wsum[j] + yhat[j+1]*wsum[j+1]) / tot_w
                yhat[j] = yhat[j+1] = avg
                wsum[j] = wsum[j+1] = tot_w
                j -= 1
            i += 1
    return x, yhat

def plot_calibration_pava(idata: az.InferenceData, pp_key: str = "y", obs_key: str = "y"):
    y_pp = idata.posterior_predictive[pp_key].stack(sample=("chain","draw")).values.T # type: ignore
    if y_pp.shape[0] < y_pp.shape[1]: 
        y_pp = y_pp.T
    p_mean = y_pp.mean(axis=0)
    y_obs = idata.observed_data[obs_key].values.ravel().astype(float) # type: ignore
    x, yhat = _pav_monotone(p_mean, y_obs)
    fig, ax = plt.subplots(figsize=(6,6))
    ax.plot([0,1],[0,1], linestyle="--")
    ax.plot(x, yhat)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency (PAV)")
    ax.set_title("Calibration (PAV-adjusted)")
    _text_box(ax, "Curve near diagonal ⇒ calibrated probs.\nAbove diag: underprediction; below: overprediction.")
    return fig

def plot_separation(idata: az.InferenceData, pp_key: str = "y", obs_key: str = "y"):
    y_pp = idata.posterior_predictive[pp_key].stack(sample=("chain","draw")).values.T # type: ignore
    if y_pp.shape[0] < y_pp.shape[1]: 
        y_pp = y_pp.T
    p_mean = y_pp.mean(axis=0)
    y_obs = idata.observed_data[obs_key].values.ravel().astype(int) # type: ignore
    order = np.argsort(p_mean)
    p_sorted = p_mean[order]
    y_sorted = y_obs[order]
    fig, ax = plt.subplots(figsize=(10,2.5))
    ax.plot(p_sorted)
    ones = np.where(y_sorted==1)[0]
    ax.vlines(ones, ymin=-0.05, ymax=0.05)
    ax.set_ylim(-0.1, 1.05)
    ax.set_title("Separation Plot")
    ax.set_xlabel("Cases sorted by predicted probability")
    ax.set_ylabel("Predicted probability")
    _text_box(ax, "Desirable: 1's concentrated on right (high probs).\nIntermingled 0/1 ⇒ weak discrimination.")
    return fig

# ---------------- Multilevel structure & comparison ----------------

def plot_forest_groups(idata: az.InferenceData, param: str, credible: float = 0.94):
    arr = idata.posterior[param].stack(sample=("chain","draw")).values # type: ignore
    if arr.ndim != 2: 
        raise ValueError(f"{param} should be 1D group effect per draw.")
    means = arr.mean(axis=0)
    hdis = np.array([_hdi(arr[:,g], credible) for g in range(arr.shape[1])])
    idx = np.argsort(means)
    fig, ax = plt.subplots(figsize=(8, 0.25*len(means) + 2))
    y = np.arange(len(means))
    ax.hlines(y, hdis[idx,0], hdis[idx,1], linewidth=2)
    ax.plot(means[idx], y, marker="o", linestyle="")
    ax.axvline(0, linestyle="--")
    ax.set_yticks(y, [f"{param}[{i}]" for i in idx])
    ax.set_title(f"Group effects: {param} (means & {int(credible*100)}% HDIs)")
    _text_box(ax, "Shrinkage: small groups have wider HDIs & means nearer 0/parent.\nLarge groups show clearer deviations.")
    fig.tight_layout()
    return fig

def plot_nested_consistency(idata: az.InferenceData, deepest: str, parent_map: np.ndarray, parent_param: Optional[str] = None):
    u_deep = idata.posterior[deepest].stack(sample=("chain","draw")).values.mean(axis=-1) # type: ignore
    fig, ax = plt.subplots(figsize=(6,6))
    if parent_param is not None:
        parent = idata.posterior[parent_param].stack(sample=("chain","draw")).values.mean(axis=-1) # type: ignore
        idx = parent_map
        x = parent[idx]
        y = u_deep
        ax.plot([x.min(), x.max()], [x.min(), x.max()], linestyle="--")
        ax.scatter(x, y, s=15)
        ax.set_xlabel(f"{parent_param} mean[parent(g)]")
        ax.set_ylabel(f"{deepest} mean[g]")
        ax.set_title("Nested consistency: child vs. parent")
        ax.annotate(f"R2≈{_r2(x, y):.2f}", xy=(0.02, 0.95), xycoords="axes fraction", va="top")
        _text_box(ax, "Points near diagonal ⇒ child effects add small deltas.\nSystematic offsets ⇒ mis-specified nesting.")
    else:
        ax.text(0.5,0.5,"Provide parent_param and parent_map for scatter diagnostic", ha="center")
    return fig

def plot_model_compare(idatas: Dict[str, az.InferenceData]):
    # Compute WAIC per model; lower WAIC is better. Plot -WAIC so "higher is better" visually.
    names = list(idatas.keys())
    waics = []
    for name in names:
        waic = az.waic(idatas[name])
        waics.append(waic.elpd_waic)
    waics = np.array(waics)
    fig, ax = plt.subplots(figsize=(8, 0.5*len(names) + 2))
    y = np.arange(len(names))
    ax.barh(y, -waics)
    ax.set_yticks(y, names)
    ax.set_xlabel("- WAIC (higher is better)")
    ax.set_title("Model comparison via WAIC")
    _text_box(ax, "Lower WAIC ⇒ better out-of-sample predictive fit.\nUse differences relative to SE to judge materiality.")
    fig.tight_layout()
    return fig
