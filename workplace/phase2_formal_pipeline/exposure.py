"""Audit the two annualization procedures directly against the AMS source rows."""
import calendar
from pathlib import Path

import numpy as np
import pandas as pd
from published_tables import TABLES, archive, source as official_csv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT / "data/raw"
BR_CAL = ROOT / "outputs/annual_nuclei/bartels_calendar.csv"
BASELINE = ROOT / "workplace/p_he_site_atmosphere/results"
RESULTS = HERE / "results"
SYMBOLS = dict(helium="He", lithium="Li", beryllium="Be", boron="B", carbon="C",
               nitrogen="N", oxygen="O")
UNIT = " m^-2sr^-1s^-1GV^-1"
BR_URL = "https://ams02.space/publications/202403/"
WIDE_URL = "https://ams02.space/publications/202102/"
BINS = ["lo", "hi"]


def dates_for_bartels():
    periods = pd.read_csv(BR_CAL, parse_dates=["start", "end"]).set_index("source_id")
    if periods.index.has_duplicates or not periods.index.is_monotonic_increasing:
        raise ValueError("Duplicate or unordered BR header")
    epoch = pd.Timestamp("2011-05-15")
    np.testing.assert_array_equal(periods.start, epoch + pd.to_timedelta(27 * (periods.index - 2426), unit="D"))
    assert ((periods.end - periods.start).dt.days == 27).all()
    return periods


def inventory_row(species, cadence, path, table, lo, hi, source, start="", end="", **extra):
    return dict(species=species, cadence=cadence, file=path.relative_to(ROOT).as_posix(),
                source=source, rmin_GV=table[lo].min(), rmax_GV=table[hi].max(),
                rigidity_bins=len(table[[lo, hi]].drop_duplicates()), rows=len(table),
                first_date=start, last_date=end, raw_fields=" | ".join(table.columns), **extra)


def summarize(year, symbol, cadence, counts, days, first, last, observations, common, missing, **extra):
    cal = 365 + calendar.isleap(year)
    return dict(year=year, species=symbol, cadence=cadence, in_common_study_years=2011 <= year <= 2019,
                calendar_days=cal, source_periods=observations, first_represented_date=str(first.date()),
                last_represented_date=str(last.date()), represented_days_any_bin=days,
                min_represented_days_per_bin=int(min(counts)), max_represented_days_per_bin=int(max(counts)),
                coverage_fraction_min=min(counts)/cal, coverage_fraction_max=max(counts)/cal,
                min_effective_observation_dates_per_bin=min(counts) if cadence == "daily_joint" else None,
                max_effective_observation_dates_per_bin=max(counts) if cadence == "daily_joint" else None,
                common_p_he_calendar_dates_in_intervals=common, missing_explanation=missing, **extra)


def read_daily(name):
    path = RAW / f"ams_{name}_daily.csv"
    data = pd.read_csv(path)
    fields = {"date YYYY-MM-DD": "date", "rigidity_min GV": "lo", "rigidity_max GV": "hi",
              f"{name}_flux{UNIT}": "flux", f"{name}_flux_error_statistical{UNIT}": "stat",
              f"{name}_flux_error_timedependent{UNIT}": "td", f"{name}_flux_error_systematic_total{UNIT}": "total"}
    f = data[list(fields)].rename(columns=fields)
    f["date"] = pd.to_datetime(f.date)
    assert not f.duplicated(["date", *BINS]).any()
    assert ((f.total >= f.td) & (f.td >= 0) & (f.stat >= 0)).all()
    f["ti"] = np.sqrt((f.total-f.td)*(f.total+f.td))
    inv = inventory_row("p" if name == "proton" else "He", "daily", path, data, "rigidity_min GV",
                        "rigidity_max GV", "https://ams02.space/publications/" + ("202105/" if name == "proton" else "202201/"),
                        str(f.date.min().date()), str(f.date.max().date()), periods=f.date.nunique(),
                        error_definition="stat; TD included in total systematic")
    return f, inv


def daily_audit():
    p, p_inv = read_daily("proton")
    he, he_inv = read_daily("helium")
    common = pd.DatetimeIndex(sorted(set(p.date) & set(he.date)))
    keys = ["date", *BINS]
    matched = p[keys].merge(he[keys], on=keys, validate="1:1")
    low = p[p.date.isin(common) & (p.hi <= he.lo.min())][keys]
    baseline = pd.read_csv(BASELINE / "p_he_annual_rigidity.csv",float_precision="round_trip")
    summaries = []
    for name, src, valid in [("proton", p, pd.concat([low, matched])), ("helium", he, matched)]:
        valid = valid.merge(src, on=keys, validate="1:1")
        for year, group in valid.groupby(valid.date.dt.year):
            stats = group.groupby(BINS).flux.agg(["mean", "size"])
            expected = baseline[(baseline.year == year) & (baseline.species == name)].sort_values(["rmin_GV", "rmax_GV"])
            np.testing.assert_allclose(stats.index.to_frame(index=False), expected[["rmin_GV", "rmax_GV"]], rtol=1e-14)
            np.testing.assert_array_equal(stats["size"], expected.n_days)
            np.testing.assert_allclose(stats["mean"], expected.mean_JR, rtol=1e-13)
            for field, output, independent in (("stat","stat_JR",True), ("td","td_ind_JR",True),
                                               ("td","td_corr_JR",False), ("ti","ti_corr_JR",False)):
                measurements = group[field]
                sums = (measurements**2 if independent else measurements).groupby([group.lo,group.hi]).sum()
                reduced = (np.sqrt(sums) if independent else sums) / stats["size"]
                np.testing.assert_allclose(reduced, expected[output], rtol=1e-13)
            dates = pd.DatetimeIndex(group.date.unique())
            summaries.append(summarize(year, "p" if name == "proton" else "He", "daily_joint", stats["size"],
                len(dates), dates.min(), dates.max(), len(dates), len(dates),
                "Only common dates and available matched rigidity bins enter. Below the He threshold use observed proton bins on common dates.",
                partial_dataset_boundary_year=year in (2011, 2019), absent_BR_ids=""))
    return common, summaries, [p_inv, he_inv]


def bartels_audit(name, symbol, periods, common):
    path = RAW / f"ams_{name}_bartels.csv"
    raw = pd.read_csv(path)
    lo, hi, br = "rigidity_min_GV", "rigidity_max_GV", "bartels_rotation_number"
    assert set(raw[br]) == set(periods.index) and not raw.duplicated([br, lo, hi]).any()
    full_grid = len(raw[[lo, hi]].drop_duplicates())
    assert (raw.groupby(br).size() == full_grid).all()
    missing = sorted(set(range(periods.index.min(), periods.index.max()+1)) - set(periods.index))
    missing_csv = " ".join(map(str, missing))
    inv = inventory_row(symbol, "Bartels", path, raw, lo, hi, BR_URL, str(periods.start.min().date()),
                        str((periods.end.max() - pd.Timedelta(days=1)).date()), periods=len(periods),
                        missing_BR=missing_csv, error_definition="stat; time dependent; time independent")
    data = raw.merge(periods, left_on=br, right_index=True, validate="many_to_one")
    product = pd.read_csv(ROOT / f"data/processed/ams_{name}_bartels_calendar_year.csv")
    summaries = []
    for year in sorted(product.year.unique()):
        start, stop = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
        part = data[(data.start < stop) & (data.end > start)].copy()
        part["days"] = (part.end.clip(upper=stop) - part.start.clip(lower=start)).dt.days
        g = part.groupby([lo, hi])
        counts = g.days.sum()
        expected = product[product.year == year].sort_values([lo, hi])
        np.testing.assert_array_equal(counts.index.to_frame(index=False), expected[[lo, hi]])
        np.testing.assert_array_equal(counts, expected.represented_days)
        np.testing.assert_array_equal(g.size(), expected.n_source_bins)
        weight = part.days / g.days.transform("sum")
        for field, output, independent in [
                ("", "flux_mean", False), ("_error_statistical", "error_stat", True),
                ("_error_time_dependent", "error_td_independent", True),
                ("_error_time_dependent", "error_td_correlated", False),
                ("_error_time_independent", "error_ti_correlated", False)]:
            values = weight * part[f"{name}_flux{field}{UNIT}"]
            sums = (values**2 if independent else values).groupby([part[lo], part[hi]]).sum()
            np.testing.assert_allclose(np.sqrt(sums) if independent else sums, expected[output], rtol=1e-11)
        dates = set()
        common_by_br = {}
        for interval in part[[br, "start", "end"]].drop_duplicates().itertuples():
            span = pd.date_range(max(start, interval.start), min(stop, interval.end), inclusive="left")
            dates.update(span)
            common_by_br[getattr(interval, br)] = len(span.intersection(common))
        range_of_changes = {}
        if year <= 2019:
            # Period means are the finest available resolution for these elements.
            # This diagnostic changes only their calendar weights.
            common_weights = part[br].map(common_by_br)
            weight_sums = common_weights.groupby([part[lo], part[hi]]).transform("sum")
            assert (weight_sums > 0).all()
            common_average = (part[f"{name}_flux{UNIT}"] * common_weights / weight_sums).groupby([part[lo], part[hi]]).sum()
            pct = 100 * (common_average.to_numpy() / expected.flux_mean.to_numpy() - 1)
            range_of_changes = dict(common_date_reweight_min_pct=pct.min(), common_date_reweight_max_pct=pct.max())
        absent_here = []
        for number in missing:
            begin = pd.Timestamp("2011-05-15") + pd.Timedelta(days=27*(number-2426))
            if begin < stop and begin + pd.Timedelta(days=27) > start:
                absent_here.append(str(number))
        summaries.append(summarize(year, symbol, "Bartels", counts, len(dates), min(dates), max(dates),
                part[br].nunique(), len(dates.intersection(common)) if year <= 2019 else None,
                "Published BR intervals weighted by calendar overlap. Actual observing dates/live time unavailable.",
                partial_dataset_boundary_year=year in (periods.start.min().year, periods.end.max().year),
                absent_BR_ids=" ".join(absent_here), **range_of_changes))
    return summaries, inv


def other_products():
    out = []
    for name in ("carbon", "oxygen"):
        path = RAW / f"ams_{name}_time_averaged.csv"
        data = pd.read_csv(path)
        out.append(inventory_row(SYMBOLS[name], "time_average", path, data, "rigidity_min GV", "rigidity_max GV",
            WIDE_URL, periods=1, error_definition="stat; acceptance; unfolding; rigidity scale; total systematic"))
    for el, link in TABLES.items():
        path = archive(el)
        data = pd.read_csv(path)
        assert not data.isna().any().any() and (data.iloc[:, 2] > 0).all()
        np.testing.assert_array_equal(data.iloc[1:, 0], data.iloc[:-1, 1])
        out.append(inventory_row(el, "published_time_average", path, data, "rigidity_min GV", "rigidity_max GV",
            f"https://ams02.space/publications/{link.split('/')[0]}/", periods=1, download_url=official_csv(el),
            error_definition="stat; acceptance; unfolding; rigidity scale; total systematic",
            treatment="Archived time average for an independent, common-support check of the heavy-group estimate."))
    out.append(dict(species="Li-6 Li-7", cadence="four_Bartels_rotations", periods=42,
        source="https://ams02.space/publications/202404/", treatment="Isotope-resolved cross reference; elemental Li is injected once."))
    return out


def main():
    RESULTS.mkdir(exist_ok=True)
    common, summary, inventory = daily_audit()
    periods = dates_for_bartels()
    for name, symbol in SYMBOLS.items():
        group, item = bartels_audit(name, symbol, periods, common)
        summary.extend(group)
        inventory.append(item)
    inventory.extend(other_products())
    pd.DataFrame(summary).sort_values(["year", "cadence", "species"]).to_csv(RESULTS / "annual_exposure_summary.csv", index=False)
    pd.DataFrame(inventory).to_csv(RESULTS / "heavy_nuclei_inventory.csv", index=False)


if __name__ == "__main__":
    main()
