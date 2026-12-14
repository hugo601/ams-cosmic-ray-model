"""Annual He/Li/Be/B/C/N/O flux products; see annual_nuclei_method.md.

Uses official BR header dates, duration weights and source-bin covariance.
Plotting helpers are shared with annual_proton_root.py; proton outputs are untouched.
"""

import argparse
import calendar
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from pypdf import PdfReader
import ROOT

from annual_proton_root import graph, label, save_canvas


BASE = Path(__file__).resolve().parents[1]
SPECIES = {'helium': 'He', 'lithium': 'Li', 'beryllium': 'Be', 'boron': 'B',
           'carbon': 'C', 'nitrogen': 'N', 'oxygen': 'O'}
UNIT = ' m^-2sr^-1s^-1GV^-1'
BR_PDF = BASE/'references/AMS_nuclei_Bartels_tables.pdf'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bartels_calendar():
    """Extract dates, NOT flux values, from official Tables S1--S147."""
    reader = PdfReader(BR_PDF)
    rows = []
    pattern = r'Bartels rotation\s+(\d+)\s*\((\w+\s+\d+,\s*\d{4})\s*-\s*(\w+\s+\d+,\s*\d{4})\)'
    for page in range(1, 148):
        text = reader.pages[page].extract_text()
        match = re.search(pattern, text)
        if not match:
            raise ValueError(f'Cannot parse BR header on PDF page {page+1}')
        br, start, end = match.groups()
        start = pd.to_datetime(start, format='%B %d, %Y')
        end = pd.to_datetime(end, format='%B %d, %Y')
        if end - start != pd.Timedelta(days=27):
            raise ValueError(f'Unexpected BR duration: {br}')
        if start != pd.Timestamp('2011-05-15') + pd.Timedelta(days=27*(int(br)-2426)):
            raise ValueError(f'Inconsistent BR index/date: {br}')
        rows.append({'source_id': int(br), 'start': start, 'end': end,
                     'header_pdf_page': page+1})
    result = pd.DataFrame(rows)
    if result.source_id.duplicated().any():
        raise ValueError('Duplicate BR headers')
    return result


def load_flux(element, cadence, br_dates):
    path = BASE/f'data/raw/ams_{element}_{cadence}.csv'
    raw = pd.read_csv(path)
    fields = {
        f'{element}_flux{UNIT}': 'flux',
        f'{element}_flux_error_statistical{UNIT}': 'stat',
    }
    if cadence == 'daily':
        fields.update({'date YYYY-MM-DD': 'start', 'rigidity_min GV': 'rmin',
                       'rigidity_max GV': 'rmax',
                       f'{element}_flux_error_timedependent{UNIT}': 'td',
                       f'{element}_flux_error_systematic_total{UNIT}': 'total'})
    else:
        fields.update({'bartels_rotation_number': 'source_id',
                       'rigidity_min_GV': 'rmin', 'rigidity_max_GV': 'rmax',
                       f'{element}_flux_error_time_dependent{UNIT}': 'td',
                       f'{element}_flux_error_time_independent{UNIT}': 'ti'})
    df = raw[list(fields)].rename(columns=fields)
    if cadence == 'daily':
        df['start'] = pd.to_datetime(df.start, format='%Y-%m-%d', errors='raise')
        df['end'] = df.start + pd.Timedelta(days=1)
        df['source_id'] = df.start.dt.strftime('%Y-%m-%d')
        if (df.total < df.td).any():
            raise ValueError('Total systematic error smaller than TD error')
        df['ti'] = np.sqrt(df.total**2-df.td**2)
    else:
        if set(df.source_id) != set(br_dates.source_id):
            raise ValueError('CSV and published BR date table do not match')
        df = df.merge(br_dates[['source_id', 'start', 'end']], on='source_id',
                      how='left', validate='many_to_one')
    nums = df[['rmin', 'rmax', 'flux', 'stat', 'td', 'ti']]
    if not np.isfinite(nums.to_numpy()).all() or (nums < 0).any().any():
        raise ValueError(f'Invalid numeric data: {path.name}')
    if (df.flux <= 0).any() or (df.rmax <= df.rmin).any() or (df.rmin <= 0).any():
        raise ValueError('Invalid positive flux or rigidity bins')
    if df.duplicated(['source_id', 'rmin', 'rmax']).any():
        raise ValueError('Duplicate source measurements')
    for _, group in df.groupby(['rmin', 'rmax']):
        group = group.sort_values('start')
        if (group.start.to_numpy()[1:] < group.end.to_numpy()[:-1]).any():
            raise ValueError('Overlapping source intervals')
    return path, df


def annual_products(df):
    """Split weights at year boundaries; never split one measurement into iid days."""
    pieces = []
    first_year = df.start.min().year
    last_year = (df.end.max()-pd.Timedelta(days=1)).year
    for year in range(first_year, last_year+1):
        begin, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year+1, 1, 1)
        part = df[(df.start < end) & (df.end > begin)].copy()
        part['overlap_start'] = part.start.clip(lower=begin)
        part['overlap_end'] = part.end.clip(upper=end)
        part['overlap_days'] = (part.overlap_end-part.overlap_start).dt.days
        part['year'] = year
        pieces.append(part)
    contributions = pd.concat(pieces, ignore_index=True)
    grouped = contributions.groupby(['year', 'rmin', 'rmax'])
    contributions['weight'] = contributions.overlap_days / grouped.overlap_days.transform('sum')
    rows = []
    for (year, lo, hi), g in contributions.groupby(['year', 'rmin', 'rmax'], sort=True):
        w = g.weight.to_numpy()
        stat = float(np.linalg.norm(w*g.stat))
        td_ind = float(np.linalg.norm(w*g.td))
        td_corr = float(np.dot(w, g.td))
        ti_corr = float(np.dot(w, g.ti))
        covered = int(g.overlap_days.sum())
        days = 365 + calendar.isleap(year)
        if covered > days or not np.isclose(w.sum(), 1):
            raise ValueError('Invalid coverage or normalized weights')
        rows.append({
            'year': year, 'rigidity_min_GV': lo, 'rigidity_max_GV': hi,
            'rigidity_mid_GV': (lo+hi)/2, 'flux_mean': float(np.dot(w, g.flux)),
            'error_stat': stat, 'error_td_independent': td_ind,
            'error_td_correlated': td_corr, 'error_ti_correlated': ti_corr,
            'error_time_independent_bins': float(np.hypot(stat, td_ind)),
            'error_total_td_independent': float(np.sqrt(stat**2+td_ind**2+ti_corr**2)),
            'error_total_td_correlated': float(np.sqrt(stat**2+td_corr**2+ti_corr**2)),
            'n_source_bins': len(g), 'represented_days': covered,
            'calendar_days': days, 'coverage_fraction': covered/days,
            'unrepresented_days': days-covered,
            'first_represented_date': g.overlap_start.min().strftime('%Y-%m-%d'),
            'end_exclusive': g.overlap_end.max().strftime('%Y-%m-%d'),
            'partial_dataset_boundary_year': year in (first_year, last_year),
        })
    annual = pd.DataFrame(rows)
    covariance = []
    # Preserve cross-year sharing of a boundary BR (including statistical error).
    # TI is a common nuisance across all years; TD has two separate scenarios.
    for (lo, hi), g in contributions.groupby(['rmin', 'rmax']):
        years = sorted(g.year.unique())
        weights = g.pivot(index='year', columns='source_id', values='weight').reindex(years).fillna(0)
        vals = g.drop_duplicates('source_id').set_index('source_id').loc[weights.columns]
        w = weights.to_numpy()
        stat_cov = (w*vals.stat.to_numpy()**2) @ w.T
        td_ind_cov = (w*vals.td.to_numpy()**2) @ w.T
        td_sum, ti_sum = w @ vals.td.to_numpy(), w @ vals.ti.to_numpy()
        ti_cov, td_corr_cov = np.outer(ti_sum, ti_sum), np.outer(td_sum, td_sum)
        for i, y1 in enumerate(years):
            for j, y2 in enumerate(years):
                covariance.append({'rigidity_min_GV': lo, 'rigidity_max_GV': hi,
                                   'year_a': y1, 'year_b': y2,
                                   'cov_stat': stat_cov[i,j], 'cov_td_independent': td_ind_cov[i,j],
                                   'cov_td_correlated': td_corr_cov[i,j], 'cov_ti_correlated': ti_cov[i,j],
                                   'cov_total_td_independent': stat_cov[i,j]+td_ind_cov[i,j]+ti_cov[i,j],
                                   'cov_total_td_correlated': stat_cov[i,j]+td_corr_cov[i,j]+ti_cov[i,j]})
    return annual, contributions, pd.DataFrame(covariance)


def monthly_coverage(df, annual):
    rows = []
    for (lo, hi), g in df.groupby(['rmin', 'rmax']):
        for year in sorted(annual.year.unique()):
            for month in range(1,13):
                start = pd.Timestamp(year, month, 1)
                end = start+pd.offsets.MonthBegin(1)
                overlap = (g.end.clip(upper=end)-g.start.clip(lower=start)).dt.days.clip(lower=0)
                rows.append({'year':year, 'month':month, 'rigidity_min_GV':lo,
                             'rigidity_max_GV':hi, 'represented_days':int(overlap.sum()),
                             'calendar_days':(end-start).days})
    return pd.DataFrame(rows)


def draw(annual, element, cadence, out):
    ROOT.gROOT.SetBatch(True)
    ROOT.gStyle.SetOptStat(0)
    ROOT.gStyle.SetEndErrorSize(5)
    ROOT.gStyle.SetTitleSize(0.045, 'XYZ')
    ROOT.gStyle.SetLabelSize(0.038, 'XYZ')
    stem = f'{element}_{cadence}'
    symbol = SPECIES[element]
    root_file = ROOT.TFile(str(out/'annual.root'), 'RECREATE')
    if root_file.IsZombie():
        raise OSError('Cannot create ROOT file')
    keep = []
    bins = annual[['rigidity_min_GV', 'rigidity_max_GV']].drop_duplicates().to_numpy()
    selected = [tuple(bins[0]), (5.90, 6.47), (16.60, 22.80) if cadence=='daily' else (16.60,18.0)]
    c = ROOT.TCanvas(stem+'_time', 'Calendar-year flux evolution', 1400, 1150)
    c.Divide(1,3,0.005,0.005)
    for i, (lo, hi) in enumerate(selected, start=1):
        pad = c.cd(i)
        pad.SetLeftMargin(0.13); pad.SetRightMargin(0.035)
        pad.SetTopMargin(0.16); pad.SetBottomMargin(0.18); pad.SetGridy()
        g = annual[np.isclose(annual.rigidity_min_GV,lo) & np.isclose(annual.rigidity_max_GV,hi)]
        if g.empty:
            raise ValueError(f'Missing selected bin: {lo}-{hi}')
        x, y, err = g.year.to_numpy(), g.flux_mean.to_numpy(), g.error_total_td_correlated.to_numpy()
        span = float(max(y+err)-min(y-err))
        frame = pad.DrawFrame(float(x.min()-1), float(min(y-err)-0.2*span),
                              float(x.max()+1), float(max(y+err)+0.25*span))
        frame.SetTitle(';Calendar year;Flux [m^{-2} s^{-1} sr^{-1} GV^{-1}]')
        frame.GetXaxis().SetNdivisions(len(x)+1, False)
        frame.GetXaxis().SetNoExponent(True)
        frame.GetYaxis().SetTitleOffset(1.25)
        total = graph(f'time_total_{i}',x,y,np.zeros(len(g)),err,[ROOT.kBlue+1,ROOT.kOrange+7,ROOT.kGreen+2][i-1])
        inner = graph(f'time_stat_td_{i}',x,y,np.zeros(len(g)),g.error_time_independent_bins,ROOT.kBlack)
        inner.SetMarkerSize(0.35)
        total.Draw('PZ SAME'); inner.Draw('PZ SAME')
        b = g[g.partial_dataset_boundary_year]
        boundary = graph(f'boundary_{i}',b.year,b.flux_mean,np.zeros(len(b)),np.zeros(len(b)),ROOT.kBlack,24)
        boundary.SetMarkerSize(1.7); boundary.Draw('P SAME')
        keep.extend([frame,total,inner,boundary])
        keep.append(label(f'AMS-02 {symbol}: {lo:.2f}-{hi:.2f} GV | annual means from {cadence} data',y=0.92,size=0.043))
        keep.append(label('Color: total error (correlated TD); black: stat + independent-bin TD',y=0.845,size=0.033))
        kind = 'observed-day' if cadence=='daily' else 'nominal BR-interval'
        keep.append(label(f'Percent: {kind} coverage; open rings: partial boundary years',y=0.025,size=0.031))
        for row in g.itertuples():
            txt = ROOT.TLatex(float(row.year),float(min(y-err)-0.13*span),f'{100*row.coverage_fraction:.1f}%')
            txt.SetTextAlign(22); txt.SetTextFont(42); txt.SetTextSize(0.03)
            txt.SetTextColor(ROOT.kGray+2); txt.Draw(); keep.append(txt)
        root_file.cd(); total.Write(); inner.Write()
    save_canvas(c,'annual_time',out,root_file)
    s = ROOT.TCanvas(stem+'_spectra','Annual spectra',1400,950)
    s.SetLeftMargin(0.12); s.SetRightMargin(0.04); s.SetBottomMargin(0.12); s.SetTopMargin(0.13)
    s.SetLogx(); s.SetLogy(); s.SetGrid()
    low = float((annual.flux_mean-annual.error_total_td_correlated).min())
    if low <= 0:
        raise ValueError('Nonpositive log-axis error endpoint')
    frame = s.DrawFrame(float(annual.rigidity_min_GV.min()*0.95),low*0.65,
                        float(annual.rigidity_max_GV.max()*1.1),
                        float((annual.flux_mean+annual.error_total_td_correlated).max()*2))
    frame.SetTitle(';Rigidity R [GV];Flux [m^{-2} s^{-1} sr^{-1} GV^{-1}]')
    legend = ROOT.TLegend(0.64,0.51,0.94,0.86)
    legend.SetBorderSize(0); legend.SetFillStyle(0); legend.SetTextSize(0.023)
    colors = [ROOT.kBlue+1,ROOT.kAzure+6,ROOT.kCyan+2,ROOT.kGreen+2,ROOT.kOrange+7,
              ROOT.kRed+1,ROOT.kMagenta+1,ROOT.kViolet+1,ROOT.kGray+2,ROOT.kTeal+3,ROOT.kPink+7,ROOT.kOrange+3]
    for i,(year,g) in enumerate(annual.groupby('year')):
        gr = graph(f'spectrum_{year}',g.rigidity_mid_GV,g.flux_mean,
                   (g.rigidity_max_GV-g.rigidity_min_GV)/2,g.error_total_td_correlated,
                   colors[i%len(colors)],24 if g.partial_dataset_boundary_year.all() else 20)
        gr.SetMarkerSize(0.65); gr.SetLineWidth(1); gr.Draw('PZ SAME')
        legend.AddEntry(gr,str(year)+(' (partial span)' if g.partial_dataset_boundary_year.all() else ''),'pe')
        keep.append(gr); root_file.cd(); gr.Write()
    legend.Draw(); keep.extend([frame,legend])
    keep.append(label(f'AMS-02 {symbol}: calendar-year spectra from {cadence} data',x=0.12,y=0.95,size=0.037))
    keep.append(label('Vertical: total error (correlated TD); horizontal: rigidity-bin extent',x=0.12,y=0.90,size=0.027))
    save_canvas(s,'annual_spectra',out,root_file)
    root_file.Close()
    c.Close(); s.Close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=BASE/'outputs/annual_nuclei')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    br_dates = bartels_calendar()
    br_dates.to_csv(args.output/'bartels_calendar.csv',index=False)
    products = [('helium','daily')] + [(element,'bartels') for element in SPECIES]
    index = []
    for element,cadence in products:
        path,df = load_flux(element,cadence,br_dates)
        annual,contributions,cov = annual_products(df)
        stem = f'{element}_{cadence}'
        out = args.output/stem
        out.mkdir(parents=True,exist_ok=True)
        dest = BASE/f'data/processed/ams_{stem}_calendar_year.csv'
        annual.to_csv(dest,index=False,float_format='%.12g')
        contributions.to_csv(out/'year_contributions.csv',index=False,float_format='%.12g')
        cov.to_csv(out/'annual_covariance.csv',index=False,float_format='%.12g')
        monthly_coverage(df,annual).to_csv(out/'monthly_coverage.csv',index=False)
        draw(annual,element,cadence,out)
        metadata = {
            'element':element,'cadence':cadence,'input':str(path.relative_to(BASE)),
            'input_sha256':sha(path),'script_sha256':sha(Path(__file__)),
            'plot_helpers_sha256':sha(BASE/'scripts/annual_proton_root.py'),
            'reference':'10.1103/PhysRevLett.'+('128.231102' if cadence=='daily' else '134.051001'),
            'br_headers_pdf_sha256':sha(BR_PDF) if cadence=='bartels' else None,
            'root_version':ROOT.gROOT.GetVersion(),'numpy_version':np.__version__,'pandas_version':pd.__version__,
            'input_rows':len(df),'annual_rows':len(annual),'flux_unit':'m^-2 s^-1 sr^-1 GV^-1',
            'source_intervals':'[start,end); nominal 27-day BR periods' if cadence=='bartels' else 'observed calendar days',
            'estimator':'source flux assumed constant on its interval; weight = year overlap duration / total represented duration',
            'coverage_kind':'nominal interval coverage, NOT detector live time or observed day count' if cadence=='bartels' else 'observed-day count / calendar days',
            'covariance':'independent source-bin statistics; TI fully correlated; TD independent or fully correlated across source bins; source bins shared by years remain correlated',
            'limitations':['missing periods not imputed','no exposure weighting','within-BR structure unknown',
                           'covariance scenarios are assumptions','cross-rigidity and cross-product covariance not supplied'],
        }
        (out/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        index.append({'product':stem,'years':f'{annual.year.min()}-{annual.year.max()}',
                      'rigidity_bins':len(annual[['rigidity_min_GV','rigidity_max_GV']].drop_duplicates()),
                      'annual_rows':len(annual),'table':str(dest.relative_to(BASE))})
        print(stem,len(annual),'annual points')
    pd.DataFrame(index).to_csv(args.output/'product_index.csv',index=False)


if __name__ == '__main__':
    main()
