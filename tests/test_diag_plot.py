import numpy as np
import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from bayesian_diag.diag_pots import (
    plot_trace,
    plot_autocorr,
    plot_rhat_ess,
    plot_divergences_pair,
    plot_energy_bfmi,
)

synthetic_idata_args = {
    "N": 100,
    "G": 5,
    "draws": 50,
    "chains": 2,
    "seed": 42
}

@pytest.fixture
def make_synthetic_idata():
    (N, G, draws, chains, seed) = (synthetic_idata_args[k] for k in ["N", "G", "draws", "chains", "seed"])
    rng = np.random.default_rng(seed)
    post = {"Intercept": rng.normal(0,1,(chains,draws)),
            "u_n5": rng.normal(0,0.5,(chains,draws,G)),
            "u_n6": rng.normal(0,0.5,(chains,draws,G*2))}
    sample_stats = {"diverging": rng.integers(0,2,(chains,draws)).astype(bool),
                    "energy": rng.normal(0,1,(chains,draws)),
                    "tree_depth": rng.integers(5,10,(chains,draws))}
    y_obs = rng.integers(0,2,(N,))
    prior_pred = {"y": rng.integers(0,2,(chains,draws,N))}
    post_pred = {"y": rng.integers(0,2,(chains,draws,N))}
    log_like  = {"y": rng.normal(-0.7, 1.0, (chains,draws,N))}
    return az.from_dict(posterior=post, sample_stats=sample_stats,
                        prior_predictive=prior_pred, posterior_predictive=post_pred,
                        observed_data={"y": y_obs}, log_likelihood=log_like)

def test_plots_smoke(make_synthetic_idata):
    idata = make_synthetic_idata
    figs = []
    figs.append(plot_trace(idata, var_names=["Intercept"]))
    figs.append(plot_autocorr(idata, var_name="Intercept"))
    figs.append(plot_rhat_ess(idata))
    figs.append(plot_divergences_pair(idata, "Intercept", "u_n5"))
    figs.append(plot_energy_bfmi(idata))
    figs.append(plot_prior_predictive(idata))
    figs.append(plot_posterior_predictive(idata))
    figs.append(plot_calibration_pava(idata))
    figs.append(plot_separation(idata))
    figs.append(plot_forest_groups(idata, "u_n5"))
    parent_map = np.tile(np.arange(5), 2)  # map 10 children to 5 parents
    figs.append(plot_nested_consistency(idata, deepest="u_n6", parent_map=parent_map, parent_param="u_n5"))
    figs.append(plot_model_compare({"m1": idata, "m2": idata}))
    for fig in figs:
        assert hasattr(fig, "savefig")
        plt.close(fig)
