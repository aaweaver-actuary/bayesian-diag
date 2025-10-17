# bayes_diag_report.py
from __future__ import annotations
from typing import Dict, Optional, Sequence
from pathlib import Path
import arviz as az
from matplotlib.figure import Figure

import matplotlib
matplotlib.use("Agg")

from diag_plots import (
    plot_trace, plot_autocorr, plot_rhat_ess, plot_divergences_pair, plot_energy_bfmi,
    plot_prior_predictive, plot_posterior_predictive, plot_calibration_pava, plot_separation,
    plot_forest_groups, plot_nested_consistency, plot_model_compare
)

DOC = {
"trace": """\
**Trace diagnostics** show whether chains have reached and are exploring the stationary distribution.
- Look for rapid mixing, no visible drifts or trends across iterations.
- Cross-chain disagreement or stickiness implies biased estimates and low effective sample size.
""",
"autocorr": """\
**Autocorrelation** quantifies dependence between successive draws.
- Fast decay to ~0 ⇒ many effectively independent draws.
- Slow decay ⇒ reparameterize (often non-centered for multilevels) or lengthen chains.
""",
"rhat_ess": """\
**R-hat** compares within-chain and between-chain variance; target ≤ 1.01.
**ESS (bulk/tail)** measures effective independent draws; larger is better (rule of thumb: ≥ 400).
""",
"divergences": """\
**Divergences (HMC/NUTS)** indicate regions where the sampler cannot follow Hamiltonian trajectories reliably.
- Clusters of divergences in parameter space suggest problematic geometry (e.g., funnels).
- Remedies: non-centered parameterization, stronger priors, more adaptation/target_accept.
""",
"energy_bfmi": """\
**Energy/BFMI**: poor overlap of energy KDEs or low BFMI (~<0.3) indicates inefficient exploration.
""",
"prior_ppc": """\
**Prior predictive checks** validate that priors imply plausible data *before* seeing the sample.
- If prior simulations are extreme or implausible, refine priors before fitting.
""",
"post_ppc": """\
**Posterior predictive checks** compare replicated data to observed data.
- Systematic mismatch implies mis-specification (missing covariates, wrong link, hierarchy).
""",
"calibration": """\
**Calibration (PAV)** for binary outcomes: compares predicted probabilities to empirical frequencies.
- Above the 45° line ⇒ underprediction; below ⇒ overprediction.
""",
"separation": """\
**Separation plot**: cases sorted by predicted probability with true labels overlaid.
- Positive cases should accumulate toward the right (higher predicted probability).
""",
"forest": """\
**Forest plot (group effects)** shows partial pooling: groups with less data shrink toward 0/parent with wider intervals.
""",
"nested": """\
**Nested consistency (child vs parent)**: verify child-level means align with parents + small deltas (points near the diagonal).
""",
"compare": """\
**Model comparison (WAIC/ELPD)**: higher ELPD (lower WAIC) indicates better out-of-sample fit. Consider uncertainty on differences.
""",
}

def _save(fig: Figure, outdir: Path, name: str) -> str:
    outdir.mkdir(parents=True, exist_ok=True)
    p = outdir / f"{name}.png"
    fig.savefig(p, dpi=140, bbox_inches="tight")
    return p.name

def generate_report(
    idatas: Dict[str, az.InferenceData],
    outdir: str,
    var_names_trace: Optional[Sequence[str]] = None,
    autocorr_var: Optional[str] = None,
    forest_param: Optional[str] = None,
    nested_deepest: Optional[str] = None,
    nested_parent_param: Optional[str] = None,
    nested_parent_map=None,
    include_prior_ppc: bool = True,
    include_posterior_ppc: bool = True,
) -> str:
    """
    Generate a Markdown report with figures saved to outdir.
    Returns path to the generated .md file.
    """
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append("# Bayesian Diagnostics Report\n")

    # Model comparison
    fig = plot_model_compare(idatas)
    png = _save(fig, out, "00_compare")
    lines += ["## Model comparison", DOC["compare"], f"![compare]({png})\n"]

    # Per-model sections
    for name, idata in idatas.items():
        lines.append(f"\n---\n\n# Model: {name}\n")

        if include_prior_ppc:
            fig = plot_prior_predictive(idata)
            png = _save(fig, out, f"{name}_01_prior_ppc")
            lines += ["## Prior predictive", DOC["prior_ppc"], f"![prior_ppc]({png})\n"]

        if include_posterior_ppc:
            fig = plot_posterior_predictive(idata)
            png = _save(fig, out, f"{name}_02_post_ppc")
            lines += ["## Posterior predictive", DOC["post_ppc"], f"![post_ppc]({png})\n"]

        # Convergence
        fig = plot_trace(idata, var_names=list(var_names_trace) if var_names_trace else None)
        png = _save(fig, out, f"{name}_03_trace")
        lines += ["## Trace diagnostics", DOC["trace"], f"![trace]({png})\n"]

        if autocorr_var is not None:
            fig = plot_autocorr(idata, var_name=autocorr_var)
            png = _save(fig, out, f"{name}_04_autocorr_{autocorr_var}")
            lines += [f"## Autocorrelation: {autocorr_var}", DOC["autocorr"], f"![autocorr]({png})\n"]

        fig = plot_rhat_ess(idata)
        png = _save(fig, out, f"{name}_05_rhat_ess")
        lines += ["## R-hat and ESS", DOC["rhat_ess"], f"![rhat_ess]({png})\n"]

        # Divergences and energy
        post_vars = list(idata.posterior.data_vars) # type: ignore
        x = post_vars[0]
        y = post_vars[1] if len(post_vars) > 1 else post_vars[0]
        fig = plot_divergences_pair(idata, x, y)
        png = _save(fig, out, f"{name}_06_divergences_{x}_vs_{y}")
        lines += ["## Divergences (NUTS)", DOC["divergences"], f"![divergences]({png})\n"]

        fig = plot_energy_bfmi(idata)
        png = _save(fig, out, f"{name}_07_energy_bfmi")
        lines += ["## Energy/BFMI", DOC["energy_bfmi"], f"![energy_bfmi]({png})\n"]

        # Calibration & Separation
        fig = plot_calibration_pava(idata)
        png = _save(fig, out, f"{name}_08_calibration")
        lines += ["## Calibration (PAV)", DOC["calibration"], f"![calibration]({png})\n"]

        fig = plot_separation(idata)
        png = _save(fig, out, f"{name}_09_separation")
        lines += ["## Separation plot", DOC["separation"], f"![separation]({png})\n"]

        # Multilevel structure
        if forest_param is not None and forest_param in idata.posterior: # type: ignore
            fig = plot_forest_groups(idata, forest_param)
            png = _save(fig, out, f"{name}_10_forest_{forest_param}")
            lines += [f"## Forest plot: {forest_param}", DOC["forest"], f"![forest]({png})\n"]

        if (nested_deepest is not None) and (nested_parent_param is not None) and (nested_parent_map is not None):
            fig = plot_nested_consistency(
                idata, deepest=nested_deepest, parent_map=nested_parent_map,
                parent_param=nested_parent_param
            )
            png = _save(fig, out, f"{name}_11_nested_consistency")
            lines += ["## Nested consistency", DOC["nested"], f"![nested]({png})\n"]

    md_path = out / "diagnostics_report.md"
    md_path.write_text("\n".join(lines))
    return str(md_path)
