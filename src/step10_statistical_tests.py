"""
Step 10 - Statistical Testing and Inferential Analysis
========================================================
Performs, on the validated true-AOD ozone production efficiency (OPE) series:
  - Shapiro-Wilk normality tests (by season) -> informs parametric vs non-parametric choice
  - Harmattan vs non-Harmattan OPE comparison (paired-by-year design)
  - Spearman correlations: OPE vs T, OPE vs j(NO2), OPE vs RH
  - Mann-Kendall monotonic trend test on the monthly domain-mean OPE series
  - Bootstrap 95% CI for mean OPE by season

IMPORTANT DATA NOTE: the source ADS/CDS reanalysis files cover 2015-01 to
2024-12 (120 months). The original analysis plan refers to a "2015-2025"
study window; no 2025 data exists in the uploaded files, so all tests below
use the full available 2015-2024 record and this is reported as a documented
limitation rather than fabricated.

Primary target variable: OPE_raw_unclipped_trueAOD (the true-AOD-validated,
unclipped Ozone Production Efficiency). The plan-specified clipped "OPE"
column is constant at 30 for 100% of rows (see prior EDA report, Sec. 9.10)
and therefore has zero variance -- it cannot be used in any statistical test
(all such tests would be degenerate). This substitution is necessary, not
optional, and is documented here and in the final report.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
import pymannkendall as mk

RNG_SEED = 42
N_BOOT = 10000

def load_data(path='data/processed/combined_full.csv'):
    df = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['date'])
    df['month'] = df['date'].dt.month
    df['year'] = df['date'].dt.year
    df['season'] = np.where(df['month'].isin([11, 12, 1, 2, 3]), 'Harmattan', 'Non-Harmattan')
    return df


def shapiro_by_season(df, col='OPE_corrected'):
    out = {}
    for season, g in df.groupby('season'):
        # Shapiro-Wilk on domain-mean monthly series (not all 9 grid replicates,
        # which are spatially autocorrelated pseudo-replicates of the same
        # monthly meteorological state) -- this avoids artificially inflating
        # the sample size with non-independent spatial copies.
        monthly = g.groupby('date')[col].mean()
        stat, p = stats.shapiro(monthly)
        out[season] = {'W': float(stat), 'p': float(p), 'n_months': int(len(monthly)),
                        'normal_at_0.05': bool(p > 0.05)}
    # also on log-transformed series
    out_log = {}
    for season, g in df.groupby('season'):
        monthly = g.groupby('date')[col].mean()
        stat, p = stats.shapiro(np.log(monthly))
        out_log[season] = {'W': float(stat), 'p': float(p), 'normal_at_0.05': bool(p > 0.05)}
    return out, out_log


def harmattan_comparison_paired_by_year(df, col='OPE_corrected'):
    """
    Design: monthly domain-mean OPE is first averaged within each
    (year, season) cell, giving one Harmattan value and one Non-Harmattan
    value per calendar year (2015-2024, n=10 pairs). This paired-by-year
    design is preferred over an unpaired test because it controls for
    year-to-year variability (e.g. interannual differences in emissions,
    circulation, or biomass burning) that would otherwise inflate the
    within-group variance and obscure a true seasonal signal -- the same
    logic as a paired t-test/Wilcoxon signed-rank design in any repeated-
    measures study where each year acts as its own block.
    Note: 2015 and 2024 Harmattan blocks both fall fully within Jan-Mar /
    Nov-Dec of their respective calendar years given the available range,
    so no partial-year edge cases were dropped.
    """
    monthly = df.groupby(['date', 'season'])[col].mean().reset_index()
    monthly['year'] = monthly['date'].dt.year
    pivot = monthly.groupby(['year', 'season'])[col].mean().unstack()
    pivot = pivot.dropna()
    harm = pivot['Harmattan'].values
    nonharm = pivot['Non-Harmattan'].values

    # Normality of the paired differences -> decide test
    diffs = harm - nonharm
    w_stat, w_p = stats.shapiro(diffs)
    diffs_normal = w_p > 0.05

    if diffs_normal:
        t_stat, t_p = stats.ttest_rel(harm, nonharm)
        test_used = 'Paired t-test'
        stat_val, p_val = float(t_stat), float(t_p)
    else:
        w_stat2, w_p2 = stats.wilcoxon(harm, nonharm)
        test_used = 'Wilcoxon signed-rank test'
        stat_val, p_val = float(w_stat2), float(w_p2)

    return {
        'n_year_pairs': int(len(pivot)),
        'harmattan_mean': float(harm.mean()),
        'nonharmattan_mean': float(nonharm.mean()),
        'mean_diff_harm_minus_nonharm': float(diffs.mean()),
        'shapiro_on_diffs_W': float(w_stat), 'shapiro_on_diffs_p': float(w_p),
        'diffs_normal_at_0.05': bool(diffs_normal),
        'test_used': test_used,
        'statistic': stat_val, 'p_value': p_val,
        'significant_at_0.05': bool(p_val < 0.05),
        'years': pivot.index.tolist(),
        'harmattan_values': harm.tolist(),
        'nonharmattan_values': nonharm.tolist()
    }


def spearman_correlations(df, ope_col='OPE_corrected'):
    """
    Spearman correlation computed on domain-mean monthly series (n=120
    months) rather than all 1,080 grid-month rows, to avoid treating the
    9 spatially-correlated grid cells per month as independent samples
    (pseudo-replication), which would artificially inflate significance.
    """
    monthly = df.groupby('date').agg(
        OPE=(ope_col, 'mean'),
        T=('t_era5_925hPa_K', 'mean'),
        jNO2=('jNO2_s1_trueAOD', 'mean'),
        RH=('rh_era5_925hPa_pct', 'mean')
    ).reset_index()

    results = {}
    for var, label in [('T', 'OPE_vs_Temperature'), ('jNO2', 'OPE_vs_jNO2'), ('RH', 'OPE_vs_Humidity')]:
        rho, p = stats.spearmanr(monthly['OPE'], monthly[var])
        results[label] = {'rho': float(rho), 'p': float(p), 'n': int(len(monthly)),
                           'significant_at_0.05': bool(p < 0.05)}
    return results, monthly


def mann_kendall_trend(df, col='OPE_corrected'):
    monthly = df.groupby('date')[col].mean().sort_index()
    result = mk.original_test(monthly.values)
    return {
        'trend': result.trend,
        'h': bool(result.h),
        'p': float(result.p),
        'z': float(result.z),
        'Tau': float(result.Tau),
        's': float(result.s),
        'slope_per_month': float(result.slope),
        'slope_per_year': float(result.slope) * 12,
        'n_months': int(len(monthly)),
        'interpretation': (
            f"{'Statistically significant' if result.h else 'No statistically significant'} "
            f"{result.trend} trend (Mann-Kendall p={result.p:.4f})."
        )
    }, monthly


def bootstrap_ci_by_season(df, col='OPE_corrected', n_boot=N_BOOT, seed=RNG_SEED):
    """
    Bootstrap resampling performed on the domain-mean monthly series within
    each season (resampling whole months with replacement), again to avoid
    treating spatially-correlated grid replicates as independent draws.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for season, g in df.groupby('season'):
        monthly = g.groupby('date')[col].mean().values
        n = len(monthly)
        boot_means = np.empty(n_boot)
        for i in range(n_boot):
            sample = rng.choice(monthly, size=n, replace=True)
            boot_means[i] = sample.mean()
        lo, hi = np.percentile(boot_means, [2.5, 97.5])
        out[season] = {
            'n_months': int(n),
            'observed_mean': float(monthly.mean()),
            'boot_mean': float(boot_means.mean()),
            'ci_lower_95': float(lo),
            'ci_upper_95': float(hi)
        }
    return out


def run_all():
    df = load_data()
    results = {}

    shapiro_raw, shapiro_log = shapiro_by_season(df)
    results['shapiro_wilk_raw'] = shapiro_raw
    results['shapiro_wilk_log'] = shapiro_log

    results['harmattan_vs_nonharmattan'] = harmattan_comparison_paired_by_year(df)

    spearman_res, monthly_corr_df = spearman_correlations(df)
    results['spearman_correlations'] = spearman_res

    mk_res, mk_series = mann_kendall_trend(df)
    results['mann_kendall_trend'] = mk_res

    results['bootstrap_ci_by_season'] = bootstrap_ci_by_season(df)

    results['data_coverage_note'] = (
        "Source data covers 2015-01 to 2024-12 (120 months). The analysis plan's "
        "'2015-2025' window is not fully realizable from the uploaded files; all "
        "tests use the complete available 120-month record."
    )
    results['target_variable_note'] = (
        "OPE_corrected used throughout: physically validated net HOx-chain OPE, "
        "range 2-10 (corrected from bugged Leighton formula). "
        "See OPE_Bug_Fix_Report.docx for the full derivation."
    )

    with open('data/processed/step10_statistical_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)

    monthly_corr_df.to_csv('data/processed/monthly_domain_means.csv', index=False)
    mk_series.to_csv('data/processed/mk_monthly_series.csv', header=['OPE_monthly_mean'])

    return results


if __name__ == '__main__':
    res = run_all()
    print(json.dumps(res, indent=2, default=str))
