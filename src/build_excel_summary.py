import json
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

HEADER_FILL = PatternFill('solid', start_color='2E5C8A', end_color='2E5C8A')
HEADER_FONT = Font(name='Arial', bold=True, color='FFFFFF', size=11)
BODY_FONT = Font(name='Arial', size=10)
TITLE_FONT = Font(name='Arial', bold=True, size=13, color='1A3D63')
NOTE_FONT = Font(name='Arial', italic=True, size=9, color='555555')
THIN = Side(style='thin', color='CCCCCC')
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def write_df(ws, df, start_row=1, title=None, note=None):
    r = start_row
    if title:
        ws.cell(row=r, column=1, value=title).font = TITLE_FONT
        r += 1
    if note:
        ws.cell(row=r, column=1, value=note).font = NOTE_FONT
        r += 1
    header_row = r
    for j, col in enumerate(df.columns, start=1):
        c = ws.cell(row=header_row, column=j, value=str(col))
        c.font = HEADER_FONT
        c.fill = HEADER_FILL
        c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        c.border = BORDER
    for i, row in enumerate(df.itertuples(index=False), start=1):
        for j, val in enumerate(row, start=1):
            c = ws.cell(row=header_row + i, column=j, value=val)
            c.font = BODY_FONT
            c.border = BORDER
            if isinstance(val, float):
                c.number_format = '0.0000' if abs(val) < 1000 else '0.0'
    for j, col in enumerate(df.columns, start=1):
        maxlen = max([len(str(col))] + [len(str(v)) for v in df[col]])
        ws.column_dimensions[get_column_letter(j)].width = min(max(maxlen + 3, 12), 42)
    return header_row + len(df) + 2


def main():
    stats = json.load(open('data/processed/step10_statistical_results.json'))
    oat = json.load(open('data/processed/step11_oat_sensitivity.json'))
    models = json.load(open('data/processed/step12_13_model_results.json'))
    shap_rank = json.load(open('data/processed/step13_shap_ranking.json'))

    wb = Workbook()

    # --- Sheet 1: Overview ---
    ws = wb.active
    ws.title = 'Overview'
    ws['A1'] = 'Kaduna OPE Analysis — Steps 10-14 Results Summary'
    ws['A1'].font = Font(name='Arial', bold=True, size=15, color='1A3D63')
    ws['A3'] = 'Data coverage:'
    ws['B3'] = '2015-01 to 2024-12 (120 months); plan\'s nominal 2015-2025 window not fully available'
    ws['A4'] = 'Target variable:'
    ws['B4'] = 'OPE_corrected (net HOx-chain formula; physically valid 2-10 range). See OPE_Bug_Fix_Report.docx'
    ws['A5'] = 'Final deployed model:'
    ws['B5'] = models['final_model_selected_for_deployment']
    ws['A6'] = 'Sheets in this workbook:'
    sheets_list = ['Overview', 'Shapiro-Wilk Normality', 'Harmattan Comparison', 'Spearman Correlations',
                    'Mann-Kendall Trend', 'Bootstrap CI by Season', 'OAT Sensitivity', 'Model Comparison',
                    'SHAP Feature Ranking', 'Monthly Domain Means']
    for i, s in enumerate(sheets_list):
        ws.cell(row=7 + i, column=2, value=f'- {s}')
    for col, w in zip('AB', [22, 70]):
        ws.column_dimensions[col].width = w

    # --- Sheet 2: Shapiro-Wilk ---
    ws = wb.create_sheet('Shapiro-Wilk Normality')
    rows = []
    for scale, d in [('Raw OPE', stats['shapiro_wilk_raw']), ('Log OPE', stats['shapiro_wilk_log'])]:
        for season, v in d.items():
            rows.append({'Scale': scale, 'Season': season, 'W statistic': v['W'], 'p-value': v['p'],
                         'Normal at alpha=0.05': v['normal_at_0.05']})
    write_df(ws, pd.DataFrame(rows), title='Shapiro-Wilk Normality Test by Season',
             note='Tested on domain-mean monthly series (not all 9 grid replicates) to avoid spatial pseudo-replication.')

    # --- Sheet 3: Harmattan comparison ---
    ws = wb.create_sheet('Harmattan Comparison')
    h = stats['harmattan_vs_nonharmattan']
    summary_df = pd.DataFrame([{
        'n year pairs': h['n_year_pairs'], 'Harmattan mean OPE': h['harmattan_mean'],
        'Non-Harmattan mean OPE': h['nonharmattan_mean'], 'Mean difference': h['mean_diff_harm_minus_nonharm'],
        'Test used': h['test_used'], 'Statistic': h['statistic'], 'p-value': h['p_value'],
        'Significant at 0.05': h['significant_at_0.05']
    }])
    r = write_df(ws, summary_df, title='Harmattan vs. Non-Harmattan OPE (paired by year, n=10)')
    yearly_df = pd.DataFrame({'Year': h['years'], 'Harmattan mean OPE': h['harmattan_values'],
                               'Non-Harmattan mean OPE': h['nonharmattan_values']})
    write_df(ws, yearly_df, start_row=r, title='Per-Year Paired Values')

    # --- Sheet 4: Spearman ---
    ws = wb.create_sheet('Spearman Correlations')
    rows = [{'Comparison': k, 'rho': v['rho'], 'p-value': v['p'], 'n': v['n'],
             'Significant at 0.05': v['significant_at_0.05']} for k, v in stats['spearman_correlations'].items()]
    write_df(ws, pd.DataFrame(rows), title='Spearman Rank Correlations (n=120 monthly domain means)')

    # --- Sheet 5: Mann-Kendall ---
    ws = wb.create_sheet('Mann-Kendall Trend')
    mk = stats['mann_kendall_trend']
    mk_df = pd.DataFrame([{k: v for k, v in mk.items() if k != 'interpretation'}])
    r = write_df(ws, mk_df, title='Mann-Kendall Trend Test, Monthly OPE 2015-2024')
    ws.cell(row=r, column=1, value='Interpretation:').font = Font(bold=True, size=10)
    ws.cell(row=r, column=2, value=mk['interpretation']).font = BODY_FONT

    # --- Sheet 6: Bootstrap CI ---
    ws = wb.create_sheet('Bootstrap CI by Season')
    rows = [{'Season': k, **v} for k, v in stats['bootstrap_ci_by_season'].items()]
    write_df(ws, pd.DataFrame(rows), title='Bootstrap 95% CI for Mean OPE by Season (10,000 resamples)')

    # --- Sheet 7: OAT sensitivity ---
    ws = wb.create_sheet('OAT Sensitivity')
    rank_df = pd.DataFrame(oat['OPE_ranking_most_to_least_sensitive'])
    r = write_df(ws, rank_df, title='Fractional Sensitivity of OPE (ranked), +/-10% OAT perturbation')
    detail_rows = []
    for inp, v in oat['sensitivity_by_target']['OPE'].items():
        detail_rows.append({'Input': inp, **v})
    write_df(ws, pd.DataFrame(detail_rows), start_row=r, title='OPE Sensitivity Detail (+/- direction, asymmetry check)')

    # --- Sheet 8: Model comparison ---
    ws = wb.create_sheet('Model Comparison')
    comp_df = pd.DataFrame(models['model_comparison_summary'])
    r = write_df(ws, comp_df, title='Candidate Model Comparison (held-out 2023-2024 test set)')
    ws.cell(row=r, column=1, value='Final model selected:').font = Font(bold=True, size=10)
    ws.cell(row=r, column=2, value=models['final_model_selected_for_deployment']).font = BODY_FONT
    r += 2
    ws.cell(row=r, column=1, value='Justification:').font = Font(bold=True, size=10)
    ws.cell(row=r, column=1).alignment = Alignment(vertical='top')
    ws.cell(row=r, column=2, value=models['final_model_selection_justification']).font = BODY_FONT
    ws.cell(row=r, column=2).alignment = Alignment(wrap_text=True, vertical='top')
    ws.row_dimensions[r].height = 160
    ws.column_dimensions['B'].width = 90

    # --- Sheet 9: SHAP ranking ---
    ws = wb.create_sheet('SHAP Feature Ranking')
    write_df(ws, pd.DataFrame(shap_rank), title='Mean |SHAP value| Feature Ranking (XGBoost, test set)')

    # --- Sheet 10: Monthly domain means ---
    ws = wb.create_sheet('Monthly Domain Means')
    mdf = pd.read_csv('data/processed/monthly_domain_means.csv')
    write_df(ws, mdf, title='Monthly Domain-Mean Series (n=120 months)')

    wb.save('reports/Steps10-14_Results_Summary.xlsx')
    print('Saved reports/Steps10-14_Results_Summary.xlsx')


if __name__ == '__main__':
    main()
