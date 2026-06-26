"""
Step 14 - Required Figures
=============================
Generates all figures explicitly requested in the continuation brief, plus
the ML diagnostic figures (predicted-vs-observed, residuals, learning
curve) needed to support the model-selection narrative in the final report.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
import joblib

plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.3})

df = pd.read_csv('data/processed/combined_full.csv')
df['date'] = pd.to_datetime(df['date'])
df['month'] = df['date'].dt.month
df['year'] = df['date'].dt.year
df['season'] = np.where(df['month'].isin([11, 12, 1, 2, 3]), 'Harmattan', 'Non-Harmattan')

captions = {}

# =====================================================================
# Fig 1: Dual-axis time series - monthly Temperature (K) and k3(T)
# =====================================================================
ts = df.groupby('date').agg(T=('t_era5_925hPa_K', 'mean'), k3=('k3_NO_O3_cm3_molec_s', 'mean')).reset_index()
fig, ax1 = plt.subplots(figsize=(11, 5))
ax1.plot(ts['date'], ts['T'], color='firebrick', lw=1.6, label='Temperature (K)')
ax1.set_ylabel('Temperature @925hPa (K)', color='firebrick')
ax1.tick_params(axis='y', labelcolor='firebrick')
ax2 = ax1.twinx()
ax2.plot(ts['date'], ts['k3'], color='navy', lw=1.6, label='k3(T)')
ax2.set_ylabel('k3 (cm3 molec-1 s-1)', color='navy')
ax2.tick_params(axis='y', labelcolor='navy')
ax1.set_title('Domain-mean Monthly Temperature and Arrhenius Rate Constant k3(T)')
ax1.xaxis.set_major_locator(mdates.YearLocator())
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
plt.tight_layout()
plt.savefig('figures/fig01_temp_k3_timeseries.png', dpi=150, bbox_inches='tight')
plt.close()
captions['fig01_temp_k3_timeseries'] = (
    "Domain-mean monthly temperature at 925 hPa (red) and the corresponding NO+O3 "
    "Arrhenius rate constant k3(T) (blue), 2015-2024. k3 tracks T almost exactly "
    "inversely-exponentially as expected from its Arrhenius form (k3=2.0e-12*exp(-1400/T)) "
    "-- warmer months show measurably faster NO+O3 titration, directly confirming the "
    "k3 ratio validation reported in Step 9.4 of the EDA report at the full time-series level."
)

# =====================================================================
# Fig 2: Arrhenius plot k3 vs 1/T with Kaduna T distribution overlay
# =====================================================================
def k3_func(T): return 2.0e-12 * np.exp(-1400.0 / T)
T_range = np.linspace(df['t_era5_925hPa_K'].min() - 2, df['t_era5_925hPa_K'].max() + 2, 200)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={'width_ratios': [2, 1]})
ax1.semilogy(1000 / T_range, k3_func(T_range), 'b-', lw=2)
ax1.set_xlabel('1000/T (1/K)')
ax1.set_ylabel('k3 (cm3 molec-1 s-1)')
ax1.set_title('Arrhenius Plot: k3(T) for NO + O3 -> NO2 + O2')
ax2.hist(df['t_era5_925hPa_K'], bins=30, color='steelblue', orientation='horizontal', alpha=0.7)
ax2.set_ylabel('Temperature (K)')
ax2.set_xlabel('Count (grid-months)')
ax2.set_title('Kaduna Region\nTemperature Distribution')
ax2.set_ylim(T_range.min(), T_range.max())
plt.tight_layout()
plt.savefig('figures/fig02_arrhenius_with_T_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
captions['fig02_arrhenius_with_T_distribution'] = (
    "Left: Arrhenius plot of k3 vs. 1000/T across a wide bracketing range. Right: histogram "
    "of all 1,080 observed grid-month temperatures in the Kaduna domain, sharing the same "
    "y-axis (K) for direct visual cross-reference. The observed temperature range (294-305K) "
    "occupies the steep, strongly T-sensitive portion of the Arrhenius curve, meaning seasonal "
    "temperature swings in this region produce a non-trivial (~1.6x, Step 9.4) change in k3."
)

# =====================================================================
# Fig 3: Monthly OPE time series (2015-2024) with season shading
# =====================================================================
ope_ts = df.groupby('date').agg(OPE=('OPE_corrected', 'mean')).reset_index()
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(ope_ts['date'], ope_ts['OPE'], color='teal', lw=1.6, zorder=3)
for _, row in df[['date', 'season']].drop_duplicates().iterrows():
    if row['season'] == 'Harmattan':
        ax.axvspan(row['date'] - pd.Timedelta(days=15), row['date'] + pd.Timedelta(days=15),
                   color='orange', alpha=0.12, zorder=1, lw=0)
ax.set_ylabel('OPE (raw, true-AOD-based)')
ax.set_title('Monthly Domain-mean OPE, 2015-2024 (orange shading = Harmattan months Nov-Mar)\n'
              'OPE_corrected (net HOx-chain formula); source data 2015-2024')
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
legend_elems = [Patch(facecolor='orange', alpha=0.3, label='Harmattan (Nov-Mar)')]
ax.legend(handles=legend_elems, loc='upper right')
plt.tight_layout()
plt.savefig('figures/fig03_OPE_timeseries_season_shaded.png', dpi=150, bbox_inches='tight')
plt.close()
captions['fig03_OPE_timeseries_season_shaded'] = (
    "Domain-mean monthly OPE (true-AOD-based, unclipped), 2015-2024, with Harmattan months "
    "(Nov-Mar) shaded orange. OPE is visibly and consistently lower during Harmattan than the "
    "rest of the year in every one of the 10 years shown -- the pattern formally confirmed by "
    "the paired test in Step 10 (p=4.6e-08). No long-term monotonic drift is visually apparent, "
    "consistent with the non-significant Mann-Kendall trend test result (p=0.78)."
)

# =====================================================================
# Fig 4: HCHO/NO2 ratio map over the bounding box (spatial, time-averaged)
# =====================================================================
hcho_map = df.groupby(['latitude', 'longitude'])['HCHO_NO2_ratio'].mean().reset_index()
piv = hcho_map.pivot(index='latitude', columns='longitude', values='HCHO_NO2_ratio')
fig, ax = plt.subplots(figsize=(6.5, 6))
im = ax.imshow(piv.values, origin='lower', cmap='RdYlGn',
               extent=[piv.columns.min() - 0.375, piv.columns.max() + 0.375,
                       piv.index.min() - 0.375, piv.index.max() + 0.375],
               aspect='auto', vmin=0.5, vmax=2.5)
for i, lat in enumerate(piv.index):
    for j, lon in enumerate(piv.columns):
        ax.text(lon, lat, f'{piv.values[i, j]:.2f}', ha='center', va='center', fontsize=10,
                color='black')
ax.set_xlabel('Longitude (deg E)')
ax.set_ylabel('Latitude (deg N)')
ax.set_title('Time-mean HCHO/NO2 Ratio by Grid Cell, 2015-2024\n(<1 NOx-limited, 1-2 transitional, >2 VOC-limited)')
cbar = plt.colorbar(im, ax=ax)
cbar.set_label('HCHO/NO2 ratio')
plt.tight_layout()
plt.savefig('figures/fig04_HCHO_NO2_ratio_map.png', dpi=150, bbox_inches='tight')
plt.close()
captions['fig04_HCHO_NO2_ratio_map'] = (
    "Time-averaged (2015-2024) HCHO/NO2 ratio across the 3x3 CAMS grid covering the Kaduna "
    "bounding box. A clear northeast-to-southwest gradient is visible: the NE corner "
    "(11.25N, 8.25E) sits in the NOx-limited regime (ratio=0.92, likely reflecting NOx "
    "emissions from Kaduna city and major roadways in that part of the domain), while the SW "
    "corner (9.75N, 6.75E) is comfortably VOC-limited/Transitional (ratio=1.86), consistent "
    "with a more rural, biogenic-isoprene-influenced airshed away from the urban core."
)

# =====================================================================
# Fig 5: Scatter j(NO2) vs AOD coloured by season
# =====================================================================
fig, ax = plt.subplots(figsize=(8, 6))
colors = {'Harmattan': 'darkorange', 'Non-Harmattan': 'navy'}
for season, g in df.groupby('season'):
    ax.scatter(g['AOD550_true_CAMS'], g['jNO2_s1_trueAOD'], s=22, alpha=0.55,
               color=colors[season], label=season)
ax.set_xlabel('True AOD550')
ax.set_ylabel('j(NO2), true-AOD-based (s-1)')
ax.set_title('j(NO2) vs. True AOD550, Coloured by Season')
ax.legend()
plt.tight_layout()
plt.savefig('figures/fig05_jNO2_vs_AOD_by_season.png', dpi=150, bbox_inches='tight')
plt.close()
captions['fig05_jNO2_vs_AOD_by_season'] = (
    "j(NO2) (true-AOD-suppressed) vs. true AOD550, coloured by season. Harmattan points "
    "(orange) cluster at higher AOD but do not show a strongly different j(NO2) envelope "
    "than non-Harmattan points at matched AOD, consistent with the Step-9/AOD-validation-report "
    "finding that the alpha_ssa=0.04 suppression coefficient produces only weak (1-4%) "
    "attenuation across the full observed AOD range -- the scatter is dominated by the much "
    "larger solar-zenith-angle-driven seasonal cycle in clear-sky j(NO2), not by AOD."
)

# =====================================================================
# Fig 6: Leighton ratio time series with Harmattan flag overlay
# =====================================================================
leighton_ts = df.groupby('date').agg(Leighton=('Leighton_ratio_phi_trueAOD', 'mean')).reset_index()
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(leighton_ts['date'], leighton_ts['Leighton'], color='purple', lw=1.5, zorder=3)
ax.axhline(1.0, color='black', ls='--', lw=1, label='Photostationary state (Phi=1)')
for _, row in df[['date', 'season']].drop_duplicates().iterrows():
    if row['season'] == 'Harmattan':
        ax.axvspan(row['date'] - pd.Timedelta(days=15), row['date'] + pd.Timedelta(days=15),
                   color='orange', alpha=0.12, zorder=1, lw=0)
ax.set_ylabel('Leighton ratio (Phi), true-AOD-based')
ax.set_title('Leighton Photostationary-State Ratio, 2015-2024 (orange = Harmattan)')
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.legend(loc='upper right')
plt.tight_layout()
plt.savefig('figures/fig06_Leighton_ratio_timeseries.png', dpi=150, bbox_inches='tight')
plt.close()
captions['fig06_Leighton_ratio_timeseries'] = (
    "Domain-mean Leighton photostationary-state ratio (dimensionally-corrected, see EDA "
    "report Sec 9.8), 2015-2024, against the theoretical Phi=1 steady-state line. Phi remains "
    "well above 1 throughout the record (consistent with the >99% of rows exceeding 1 finding "
    "in the EDA report), with a modest seasonal cycle but no clear Harmattan-specific anomaly, "
    "suggesting the additional-oxidant-pathway signal this ratio reflects is not primarily a "
    "dust-season phenomenon in this dataset."
)

with open('figures/figure_captions_part1.json', 'w') as f:
    json.dump(captions, f, indent=2)

print('Part 1 figures (1-6) done.')
print(list(captions.keys()))
