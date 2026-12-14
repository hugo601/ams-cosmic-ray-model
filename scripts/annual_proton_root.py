"""Calendar-year means of observed AMS proton days; plots use PyROOT only.

See annual_proton_method.md for estimand, references and covariance assumptions.
Run from any directory: .venv/bin/python scripts/annual_proton_root.py
"""

import argparse
import calendar
import hashlib
import json
from array import array
from pathlib import Path

import numpy as np
import pandas as pd
import ROOT


BASE = Path(__file__).resolve().parents[1]
COLUMNS = {
    'date YYYY-MM-DD': 'date',
    'rigidity_min GV': 'rmin',
    'rigidity_max GV': 'rmax',
    'proton_flux m^-2sr^-1s^-1GV^-1': 'flux',
    'proton_flux_error_statistical m^-2sr^-1s^-1GV^-1': 'stat',
    'proton_flux_error_timedependent m^-2sr^-1s^-1GV^-1': 'td',
    'proton_flux_error_systematic_total m^-2sr^-1s^-1GV^-1': 'syst',
}


def load_data(path):
    df = pd.read_csv(path)
    if set(df.columns) != set(COLUMNS):
        raise ValueError('Unexpected input columns; check the AMS table definition.')
    df = df.rename(columns=COLUMNS)
    df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%d', errors='raise')
    if df.duplicated(['date', 'rmin', 'rmax']).any():
        raise ValueError('Duplicate date-rigidity entries.')
    nums = df[['rmin', 'rmax', 'flux', 'stat', 'td', 'syst']]
    if not np.isfinite(nums.to_numpy()).all() or (nums < 0).any().any():
        raise ValueError('Invalid numeric entries; no silent removal is allowed.')
    if (df.rmin <= 0).any() or (df.rmax <= df.rmin).any() or (df.flux <= 0).any():
        raise ValueError('Invalid rigidity bins or flux.')
    if (df.syst < df.td).any():
        raise ValueError('Total systematic error is smaller than its time-dependent part.')
    df['ti'] = np.sqrt(df.syst**2 - df.td**2)
    df['year'] = df.date.dt.year
    return df.sort_values(['date', 'rmin'])


def aggregate(df):
    records = []
    for (year, lo, hi), g in df.groupby(['year', 'rmin', 'rmax'], sort=True):
        n = len(g)
        days = 366 if calendar.isleap(year) else 365
        stat = float(np.sqrt(np.square(g.stat).sum()) / n)
        td_ind = float(np.sqrt(np.square(g.td).sum()) / n)
        td_corr = float(g.td.mean())
        ti_corr = float(g.ti.mean())
        records.append({
            'year': int(year), 'rigidity_min_GV': lo, 'rigidity_max_GV': hi,
            'rigidity_mid_GV': (lo + hi) / 2,
            'flux_mean': float(g.flux.mean()),
            'error_stat': stat,
            'error_td_independent': td_ind,
            'error_td_correlated': td_corr,
            'error_ti_correlated': ti_corr,
            'error_time_independent_days': float(np.hypot(stat, td_ind)),
            'error_total_td_independent': float(np.sqrt(stat**2 + td_ind**2 + ti_corr**2)),
            'error_total_td_correlated': float(np.sqrt(stat**2 + td_corr**2 + ti_corr**2)),
            'daily_flux_std': float(g.flux.std(ddof=1)),
            'n_observed_days': n, 'calendar_days': days,
            'coverage_fraction': n / days, 'n_missing_days': days - n,
            'first_observed_date': g.date.min().strftime('%Y-%m-%d'),
            'last_observed_date': g.date.max().strftime('%Y-%m-%d'),
            'partial_dataset_boundary_year': year in (df.year.min(), df.year.max()),
        })
    result = pd.DataFrame(records)
    if not np.isfinite(result.select_dtypes(include='number').to_numpy()).all():
        raise ValueError('Non-finite annual result.')
    return result


def graph(name, x, y, ex, ey, color, marker=20):
    args = [array('d', np.asarray(v, dtype=float)) for v in (x, y, ex, ey)]
    g = ROOT.TGraphErrors(len(x), *args)
    g.SetName(name)
    g.SetMarkerStyle(marker)
    g.SetMarkerSize(1.05)
    g.SetMarkerColor(color)
    g.SetLineColor(color)
    g.SetLineWidth(2)
    return g


def label(text, x=0.15, y=0.93, size=0.035):
    t = ROOT.TLatex()
    t.SetNDC(True)
    t.SetTextFont(42)
    t.SetTextSize(size)
    t.DrawLatex(x, y, text)
    return t


def save_canvas(canvas, name, out, root_file):
    root_file.cd()
    canvas.Write()
    for ext in ('png', 'pdf'):
        canvas.SaveAs(str(out / f'{name}.{ext}'))


def draw(annual, out):
    ROOT.gROOT.SetBatch(True)
    ROOT.gStyle.SetOptStat(0)
    ROOT.gStyle.SetEndErrorSize(5)
    ROOT.gStyle.SetTitleFont(42, 'XYZ')
    ROOT.gStyle.SetLabelFont(42, 'XYZ')
    ROOT.gStyle.SetTitleSize(0.045, 'XYZ')
    ROOT.gStyle.SetLabelSize(0.038, 'XYZ')
    root_file = ROOT.TFile(str(out / 'annual_proton.root'), 'RECREATE')
    if root_file.IsZombie():
        raise OSError('Cannot create ROOT output.')
    keep = []  # Keep PyROOT objects alive until canvases are serialized.
    selected = [(1.00, 1.16), (5.90, 6.47), (16.60, 22.80)]
    colors = [ROOT.kBlue + 1, ROOT.kOrange + 7, ROOT.kGreen + 2]
    c = ROOT.TCanvas('annual_time', 'Annual proton flux evolution', 1350, 1150)
    c.Divide(1, 3, 0.005, 0.005)
    for i, ((lo, hi), color) in enumerate(zip(selected, colors), start=1):
        pad = c.cd(i)
        pad.SetLeftMargin(0.13)
        pad.SetRightMargin(0.035)
        pad.SetTopMargin(0.16)
        pad.SetBottomMargin(0.18)
        pad.SetGridy()
        g = annual[(annual.rigidity_min_GV == lo) & (annual.rigidity_max_GV == hi)]
        x, y = g.year.to_numpy(), g.flux_mean.to_numpy()
        err = g.error_total_td_correlated.to_numpy()
        span = float(max(y + err) - min(y - err))
        frame = pad.DrawFrame(float(x.min() - 1), float(min(y - err) - 0.20 * span),
                              float(x.max() + 1), float(max(y + err) + 0.25 * span))
        frame.SetTitle(';Calendar year;Flux [m^{-2} s^{-1} sr^{-1} GV^{-1}]')
        frame.GetXaxis().SetNdivisions(annual.year.nunique() + 1, False)
        frame.GetXaxis().SetNoExponent(True)
        frame.GetYaxis().SetTitleOffset(1.25)
        total = graph(f'time_total_bin_{i}', x, y, np.zeros(len(g)), err, color)
        total.Draw('PZ SAME')
        inner = graph(f'time_stat_td_ind_bin_{i}', x, y, np.zeros(len(g)),
                      g.error_time_independent_days, ROOT.kBlack, 20)
        inner.SetMarkerSize(0.35)
        inner.Draw('PZ SAME')
        boundary = g[g.partial_dataset_boundary_year]
        partial = graph(f'partial_year_bin_{i}', boundary.year, boundary.flux_mean,
                        np.zeros(len(boundary)), np.zeros(len(boundary)), ROOT.kBlack, 24)
        partial.SetMarkerSize(1.7)
        partial.Draw('P SAME')
        keep.extend([frame, total, inner, partial])
        keep.append(label(f'AMS-02 proton: {lo:.2f}-{hi:.2f} GV | observed-day calendar-year means', y=0.92, size=0.043))
        keep.append(label('Color: total error (correlated TD scenario); black: stat + independent TD', y=0.845, size=0.033))
        keep.append(label('Open rings: 2011 / 2019 partial span; all years have coverage reported in CSV', y=0.025, size=0.032))
        for _, row in g.iterrows():
            txt = ROOT.TLatex(float(row.year), float(min(y - err) - 0.13 * span),
                             f'{100 * row.coverage_fraction:.1f}%')
            txt.SetTextAlign(22)
            txt.SetTextFont(42)
            txt.SetTextSize(0.031)
            txt.SetTextColor(ROOT.kGray + 2)
            txt.Draw()
            keep.append(txt)
        root_file.cd()
        total.Write()
        inner.Write()
    save_canvas(c, 'annual_proton_time', out, root_file)

    spectra = ROOT.TCanvas('annual_spectra', 'Calendar-year proton spectra', 1400, 950)
    spectra.SetLeftMargin(0.12)
    spectra.SetRightMargin(0.04)
    spectra.SetBottomMargin(0.12)
    spectra.SetTopMargin(0.13)
    spectra.SetLogx()
    spectra.SetLogy()
    spectra.SetGrid()
    ymin = float((annual.flux_mean - annual.error_total_td_correlated).min() * 0.65)
    ymax = float((annual.flux_mean + annual.error_total_td_correlated).max() * 2)
    frame = spectra.DrawFrame(0.95, ymin, 110, ymax)
    frame.SetTitle(';Rigidity R [GV];Flux [m^{-2} s^{-1} sr^{-1} GV^{-1}]')
    palette = [ROOT.kBlue+1, ROOT.kAzure+6, ROOT.kCyan+2, ROOT.kGreen+2,
               ROOT.kOrange+7, ROOT.kRed+1, ROOT.kMagenta+1, ROOT.kViolet+1, ROOT.kGray+2]
    legend = ROOT.TLegend(0.66, 0.55, 0.94, 0.86)
    legend.SetBorderSize(0)
    legend.SetFillStyle(0)
    legend.SetTextSize(0.025)
    for idx, (year, group) in enumerate(annual.groupby('year')):
        g = graph(f'spectrum_{year}', group.rigidity_mid_GV, group.flux_mean,
                  (group.rigidity_max_GV - group.rigidity_min_GV)/2,
                  group.error_total_td_correlated, palette[idx % len(palette)],
                  24 if group.partial_dataset_boundary_year.all() else 20)
        g.SetMarkerSize(0.65)
        g.SetLineWidth(1)
        g.Draw('PZ SAME')
        legend.AddEntry(g, f'{year}' + (' (partial span)' if group.partial_dataset_boundary_year.all() else ''), 'pe')
        keep.append(g)
        root_file.cd()
        g.Write()
    legend.Draw()
    keep.extend([frame, legend])
    keep.append(label('AMS-02: calendar-year observed-day proton spectra', x=0.12, y=0.95, size=0.037))
    keep.append(label('Vertical: total error (correlated TD scenario); horizontal: rigidity-bin extent', x=0.12, y=0.90, size=0.027))
    save_canvas(spectra, 'annual_proton_spectra', out, root_file)
    root_file.Close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=BASE/'data/raw/ams_proton_daily.csv')
    parser.add_argument('--output', type=Path, default=BASE/'outputs/annual_proton')
    parser.add_argument('--table', type=Path, default=BASE/'data/processed/ams_proton_calendar_year.csv')
    args = parser.parse_args()
    df = load_data(args.input)
    annual = aggregate(df)
    args.output.mkdir(parents=True, exist_ok=True)
    args.table.parent.mkdir(parents=True, exist_ok=True)
    annual.to_csv(args.table, index=False, float_format='%.12g')
    monthly = df.groupby(['year', 'rmin', 'rmax', df.date.dt.month.rename('month')]).size()
    idx = pd.MultiIndex.from_tuples(
        [(int(row.year), row.rigidity_min_GV, row.rigidity_max_GV, month)
         for row in annual.itertuples() for month in range(1, 13)],
        names=['year', 'rmin', 'rmax', 'month'])
    monthly = monthly.reindex(idx, fill_value=0).rename('observed_days').reset_index()
    monthly['calendar_days'] = [calendar.monthrange(y, m)[1] for y, m in zip(monthly.year, monthly.month)]
    monthly.to_csv(args.output/'monthly_coverage.csv', index=False)
    draw(annual, args.output)
    metadata = {
        'input': str(args.input.resolve()),
        'input_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'root_version': ROOT.gROOT.GetVersion(),
        'numpy_version': np.__version__, 'pandas_version': pd.__version__,
        'input_rows': len(df), 'annual_rows': len(annual),
        'unit': 'm^-2 s^-1 sr^-1 GV^-1',
        'estimator': 'equal-duration arithmetic mean of observed days within each calendar year and rigidity bin',
        'missing_days': 'not filled; coverage is not an uncertainty correction',
        'plot_error': 'stat independent; TD fully correlated within year; TI fully correlated within year; components combined in quadrature',
        'alternative_error': 'TD independent across days; TI fully correlated',
        'covariance_status': 'assumed scenarios, not a published AMS covariance matrix',
        'references': ['10.1103/PhysRevLett.127.271102', '10.1103/PhysRevLett.128.231102'],
    }
    (args.output/'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Wrote {len(annual)} annual bins to {args.table}')
    print(f'ROOT plots and coverage diagnostics: {args.output}')


if __name__ == '__main__':
    main()
