"""
Step 13 (continued) - SHAP Interpretability Analysis
=======================================================
SHAP (SHapley Additive exPlanations) analysis for the final deployed
XGBoost OPE surrogate model, using the exact TreeExplainer (not an
approximation), evaluated on the held-out 2023-2024 test set (the same
data used for the reported test-set accuracy metrics, so importance
rankings reflect genuine out-of-sample explanatory behaviour, not
in-sample fit).
"""
import json
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from step12_13_ml_surrogate import load_and_split, FEATURE_COLS, TARGET_RAW

plt.rcParams.update({'font.size': 10})


def run_shap():
    df, train, val, test = load_and_split()
    model = joblib.load('models/xgboost_ope_surrogate.pkl')

    Xtest = test[FEATURE_COLS]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(Xtest)

    # ---- Summary plot (beeswarm) ----
    plt.figure(figsize=(9, 7))
    shap.summary_plot(shap_values, Xtest, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig('figures/fig_shap_summary_beeswarm.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ---- Bar plot (mean |SHAP|) ----
    plt.figure(figsize=(8, 7))
    shap.summary_plot(shap_values, Xtest, plot_type='bar', show=False, max_display=15)
    plt.tight_layout()
    plt.savefig('figures/fig_shap_importance_bar.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ---- Dependence plot: Temperature effect on OPE (explicitly requested) ----
    plt.figure(figsize=(7, 5.5))
    shap.dependence_plot('t_era5_925hPa_K', shap_values.values, Xtest,
                          interaction_index='rh_era5_925hPa_pct', show=False)
    plt.title('SHAP Dependence: Temperature Effect on log(OPE)\n(colour = relative humidity)')
    plt.xlabel('Temperature at 925 hPa (K)')
    plt.ylabel('SHAP value (impact on log-OPE prediction)')
    plt.tight_layout()
    plt.savefig('figures/fig_shap_dependence_temperature.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ---- Dependence plot: humidity (top correlate from Step 10) ----
    plt.figure(figsize=(7, 5.5))
    shap.dependence_plot('rh_era5_925hPa_pct', shap_values.values, Xtest,
                          interaction_index='t_era5_925hPa_K', show=False)
    plt.title('SHAP Dependence: Relative Humidity Effect on log(OPE)')
    plt.xlabel('Relative humidity at 925 hPa (%)')
    plt.ylabel('SHAP value')
    plt.tight_layout()
    plt.savefig('figures/fig_shap_dependence_humidity.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ---- Numeric summary: mean |SHAP| ranking ----
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    ranking = sorted(zip(FEATURE_COLS, mean_abs_shap), key=lambda x: -x[1])
    ranking_out = [{'feature': f, 'mean_abs_shap': float(v)} for f, v in ranking]

    with open('data/processed/step13_shap_ranking.json', 'w') as f:
        json.dump(ranking_out, f, indent=2)

    print(json.dumps(ranking_out, indent=2))
    return ranking_out


if __name__ == '__main__':
    run_shap()
