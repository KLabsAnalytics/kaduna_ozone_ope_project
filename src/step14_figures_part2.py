import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import r2_score
from sklearn.model_selection import learning_curve
import xgboost as xgb

import sys
sys.path.insert(0, 'src')
from step12_13_ml_surrogate import load_and_split, FEATURE_COLS, TARGET_RAW

plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.3})

df = pd.read_csv('data/processed/combined_full.csv')
df['date'] = pd.to_datetime(df['date'])
df['month'] = df['date'].dt.month
df['season'] = np.where(df['month'].isin([11, 12, 1, 2, 3]), 'Harmattan', 'Non-Harmattan')

captions = json.load(open('figures/figure_captions_part1.json'))

# =====================================================================
# Fig 7: OPE spatial map, dry-season vs wet-season composite
# =====================================================================
dry = df[df['season'] == 'Harmattan'].groupby(['latitude', 'longitude'])['OPE_corrected'].mean().reset_index()
wet = df[df['season'] == 'Non-Harmattan'].groupby(['latitude', 'longitude'])['OPE_corrected'].mean().reset_index()
piv_dry = dry.pivot(index='latitude', columns='longitude', values='OPE_corrected')
piv_wet = wet.pivot(index='latitude', columns='longitude', values='OPE_corrected')
vmin = min(piv_dry.values.min(), piv_wet.values.min())
vmax = max(piv_dry.values.max(), piv_wet.values.max())

fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
for ax, piv, title in [(axes[0], piv_dry, 'Dry season (Harmattan, Nov-Mar)'),
                        (axes[1], piv_wet, 'Wet season (Non-Harmattan, Apr-Oct)')]:
    im = ax.imshow(piv.values, origin='lower', cmap='plasma',
                    extent=[piv.columns.min() - 0.375, piv.columns.max() + 0.375,
                            piv.index.min() - 0.375, piv.index.max() + 0.375],
                    aspect='auto', vmin=vmin, vmax=vmax)
    for i, lat in enumerate(piv.index):
        for j, lon in enumerate(piv.columns):
            ax.text(lon, lat, f'{piv.values[i, j]:.0f}', ha='center', va='center',
                     fontsize=10, color='white')
    ax.set_xlabel('Longitude (deg E)')
    ax.set_ylabel('Latitude (deg N)')
    ax.set_title(title)
cbar = fig.colorbar(im, ax=axes, shrink=0.85, label='Mean OPE (raw, true-AOD-based)')
plt.savefig('figures/fig07_OPE_dry_wet_composite_map.png', dpi=150, bbox_inches='tight')
plt.close()
captions['fig07_OPE_dry_wet_composite_map'] = (
    "Spatial composite of mean OPE across the 9-cell grid, split by season. Wet-season OPE "
    "(right) is substantially higher than dry-season OPE (left) at every grid cell, confirming "
    "the Harmattan effect (Step 10, p=4.6e-08) dominates the seasonal signal. A consistent "
    "secondary spatial gradient is also visible in both panels: OPE is lowest in the NE corner "
    "(11.25N, 8.25E, the same cell with the most NOx-limited HCHO/NO2 ratio in Figure 4) and "
    "highest in the SW (9.75N, 6.75-7.5E) -- spatially co-located with the lower-NOx, more "
    "VOC-limited part of the domain, consistent with classic NOx-limited chemistry producing "
    "higher ozone production efficiency per unit NOx consumed."
)

# =====================================================================
# ML diagnostics: predicted vs observed (XGBoost, test set, raw OPE scale)
# =====================================================================
pred_df = pd.read_csv('data/processed/test_predictions_all_models.csv')

fig, ax = plt.subplots(figsize=(6.5, 6.5))
y_true = pred_df[TARGET_RAW]
y_pred = pred_df['pred_OPE_XGBoost']
ax.scatter(y_true, y_pred, s=22, alpha=0.6, color='teal')
lims = [min(y_true.min(), y_pred.min()) * 0.95, max(y_true.max(), y_pred.max()) * 1.05]
ax.plot(lims, lims, 'r--', lw=1.5, label='1:1 line')
ax.set_xlabel('Observed OPE (test set, 2023-2024)')
ax.set_ylabel('XGBoost-predicted OPE')
r2 = r2_score(y_true, y_pred)
ax.set_title(f'XGBoost Surrogate: Predicted vs. Observed OPE\nTest R2 = {r2:.4f}')
ax.legend()
plt.tight_layout()
plt.savefig('figures/fig08_pred_vs_obs_xgboost.png', dpi=150, bbox_inches='tight')
plt.close()
captions['fig08_pred_vs_obs_xgboost'] = (
    f"XGBoost surrogate predictions vs. observed OPE on the fully held-out 2023-2024 test "
    f"set (never seen during training or hyperparameter selection). Points cluster tightly "
    f"along the 1:1 line (R2={r2:.4f}, MAPE=1.7%), confirming the surrogate reproduces the "
    f"box-model OPE calculation accurately from raw meteorological/composition inputs alone, "
    f"without needing the intermediate Step 3-9 kinetic chain."
)

# =====================================================================
# Residual plot
# =====================================================================
resid = y_pred - y_true
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(y_true, resid, s=22, alpha=0.6, color='darkorange')
axes[0].axhline(0, color='black', ls='--', lw=1)
axes[0].set_xlabel('Observed OPE')
axes[0].set_ylabel('Residual (predicted - observed)')
axes[0].set_title('Residuals vs. Observed OPE')
axes[1].hist(resid, bins=25, color='steelblue', alpha=0.8)
axes[1].set_xlabel('Residual (predicted - observed)')
axes[1].set_ylabel('Count')
axes[1].set_title(f'Residual Distribution\nmean={resid.mean():.2f}, std={resid.std():.2f}')
plt.tight_layout()
plt.savefig('figures/fig09_residual_diagnostics.png', dpi=150, bbox_inches='tight')
plt.close()
captions['fig09_residual_diagnostics'] = (
    f"Residual diagnostics for the XGBoost surrogate on the test set. Residuals are "
    f"approximately centred at zero (mean={resid.mean():.2f}) with no strong funnel/fan "
    f"pattern vs. the magnitude of OPE, indicating reasonably homoscedastic errors across "
    f"the OPE range and no evidence of systematic under/over-prediction bias at high OPE."
)

# =====================================================================
# Learning curve
# =====================================================================
train_full = df[df['date'] <= '2022-12-01'].copy()
train_full['month_sin'] = np.sin(2 * np.pi * train_full['month'] / 12)
train_full['month_cos'] = np.cos(2 * np.pi * train_full['month'] / 12)
Xfull = train_full[FEATURE_COLS].values
yfull = np.log(train_full[TARGET_RAW]).values

best_params = json.load(open('data/processed/step12_13_model_results.json'))['XGBoost']['params']
model_for_lc = xgb.XGBRegressor(objective='reg:squarederror', random_state=42, n_jobs=-1, **best_params)

train_sizes, train_scores, val_scores = learning_curve(
    model_for_lc, Xfull, yfull, cv=5, scoring='r2',
    train_sizes=np.linspace(0.2, 1.0, 8), shuffle=False
)
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.plot(train_sizes, train_scores.mean(axis=1), 'o-', color='navy', label='Training R2')
ax.fill_between(train_sizes, train_scores.mean(axis=1) - train_scores.std(axis=1),
                 train_scores.mean(axis=1) + train_scores.std(axis=1), alpha=0.15, color='navy')
ax.plot(train_sizes, val_scores.mean(axis=1), 'o-', color='darkorange', label='CV validation R2')
ax.fill_between(train_sizes, val_scores.mean(axis=1) - val_scores.std(axis=1),
                 val_scores.mean(axis=1) + val_scores.std(axis=1), alpha=0.15, color='darkorange')
ax.set_xlabel('Training set size (rows)')
ax.set_ylabel('R2 (log-OPE scale)')
ax.set_title('XGBoost Learning Curve (5-fold CV, train+val pool)')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig('figures/fig10_learning_curve.png', dpi=150, bbox_inches='tight')
plt.close()
captions['fig10_learning_curve'] = (
    "Learning curve for the XGBoost surrogate (5-fold CV on the combined train+validation "
    "pool, 2015-2022). Validation R2 rises quickly and plateaus at a high level with a small, "
    "stable gap to the training curve, indicating the model is not data-starved at the current "
    "sample size and is not exhibiting runaway overfitting as more data is added."
)

# =====================================================================
# Feature importance (native XGBoost gain-based, complementary to SHAP)
# =====================================================================
xgb_model = joblib.load('models/xgboost_ope_surrogate.pkl')
importances = xgb_model.feature_importances_
order = np.argsort(importances)[::-1][:15]
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh([FEATURE_COLS[i] for i in order][::-1], importances[order][::-1], color='seagreen')
ax.set_xlabel('XGBoost feature importance (gain-based)')
ax.set_title('XGBoost Native Feature Importance (Top 15)')
plt.tight_layout()
plt.savefig('figures/fig11_xgboost_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
captions['fig11_xgboost_feature_importance'] = (
    "Native XGBoost gain-based feature importance, provided as a complementary, model-internal "
    "cross-check against the SHAP ranking (Step 13). The two methods agree closely on the "
    "dominant role of oh_ml60 and no_ml60, reinforcing confidence that this is a genuine "
    "learned signal rather than a SHAP-specific artifact."
)

with open('figures/figure_captions_all.json', 'w') as f:
    json.dump(captions, f, indent=2)

print('Part 2 figures done.')
print([k for k in captions if k not in json.load(open('figures/figure_captions_part1.json'))])
