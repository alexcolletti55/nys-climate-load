# Results tables: column guide

Every table here is produced by a script in `scripts/` and can be regenerated from the
public data (see the main README). Units are in the column name: `_c` = °C, `_mw` = MW,
`_pct` = percent, `_per_c` = per 1 °C of warming.

**Models** (fitted in `scripts/load_model.py`, one per zone, on daily peak load):

| Model | Weather terms |
|---|---|
| M1 | temperature only: cooling today, cooling yesterday, heating |
| M2 | M1 + humidity (dewpoint above a threshold, on cooling days) |
| M3 | M1 with the daily mean **heat index** in place of temperature on the cooling side |
| M4 | M1 + a squared cooling term (load rises faster on the hottest days) |
| M5 | M4 + M2's humidity term |

All models also include month, day-of-week and holiday effects and a linear time trend.
The regression terms are named `cooling_today` = max(0, T − Tc), `cooling_yesterday`
(the same for the previous day), `heating` = max(0, Th − T), `cooling_squared` =
`cooling_today`², and `humidity` = max(0, Td − Td0) on days with T > Tc, where T is the daily
mean temperature and Td the daily mean dewpoint.

**Zones:** J = New York City (LaGuardia), K = Long Island (Islip), C = Central NY (Syracuse).

---

## load_model_coefficients.csv
Full-sample fits, 2015–2025 (outage days and the spring-2020 COVID lockdown excluded).
One row per zone × model.

| Column | Meaning |
|---|---|
| `n_days` | days used in the fit |
| `cooling_balance_point_c` | Tc: daily mean temperature above which load rises with heat (grid search) |
| `heating_balance_point_c` | Th: daily mean temperature below which load rises with cold |
| `humidity_dewpoint_threshold_c` | Td0: dewpoint above which humidity adds load (M2, M5 only) |
| `cooling_sensitivity_mw_per_c` | **headline number**: MW added to the daily peak when today *and* yesterday are 1 °C warmer (cooling_today + cooling_yesterday coefficients; for M4/M5 also the curvature term), evaluated at the zone's mean summer temperature |
| `cooling_sensitivity_ci95_low` / `_high` | 95% confidence interval of the above (Newey–West standard errors) |
| `cooling_sensitivity_pct_of_summer_peak` | the same sensitivity as % of the mean summer daily peak, per °C |
| `cooling_sensitivity_pct_ci95_halfwidth` | ± half-width of its 95% CI, in percentage points |
| `summer_mean_daily_temp_c` | mean June–August daily mean temperature in the fit sample |
| `hot_day_temp_c_95th_percentile` | 95th percentile of June–August daily mean temperature ("hot day") |
| `hot_day_cooling_sensitivity_*` | cooling sensitivity evaluated on a hot day. Equal to the summer value for M1–M3 (straight line); larger for M4/M5 (curved) |
| `heating_sensitivity_mw_per_c` | MW added to the daily peak per 1 °C colder below Th |
| `heating_sensitivity_pct_of_winter_peak` | the same, as % of the mean December–February daily peak |
| `mean_summer_daily_peak_mw` | mean June–August daily peak load |
| `r_squared` | share of day-to-day variation in peak load explained by the model |
| `humidity_effect_mw_per_c_dewpoint` | MW per 1 °C of dewpoint above Td0 on cooling days (M2, M5) |
| `humidity_effect_p_value` | p-value of that coefficient |
| `cooling_curvature_mw_per_c2` | coefficient on `cooling_squared` (M4, M5) |
| `cooling_curvature_p_value` | p-value of that coefficient |

## load_model_validation.csv
Out-of-sample test: balance points and coefficients fitted on 2015–2021 only, then used to
predict 2022–2025.

| Column | Meaning |
|---|---|
| `n_test_days` | days in 2022–2025 used for testing |
| `test_rmse_mw` | root-mean-square error of predicted daily peak |
| `test_rmse_pct_of_mean_peak` | RMSE as % of the mean daily peak in the test years |
| `test_mape_pct` | mean absolute percentage error |
| `test_top5pct_days_rmse_mw` | RMSE on the 5% of test days with the highest load |
| `test_top5pct_days_bias_mw` | mean error (actual − predicted) on those days; **positive = model under-predicts** |
| `cooling_balance_point_c`, … | balance points chosen from the training years |

## load_sensitivity_over_time.csv
M1 refitted in rolling 5-year windows (balance points held at the full-sample values).
`window` = years used, `center_year` = middle year, `mean_summer_daily_peak_mw` = that window's
average June–August daily peak (the denominator of the % column, so a change in the % can be
traced to the MW sensitivity or to the baseline peak); the `cooling_sensitivity_*` columns are
defined as above.

## projections_summary.csv
From `scripts/projections.py`. Past weather years (2005–2025 for J and K, 2002–2025 for C)
are warmed by `warming_c` (0–3 °C) at constant relative humidity and run through models M5
(central estimate) and M1, with today's grid held fixed. `_lo` / `_hi` = 2.5th–97.5th
percentiles over 1,000 draws of the model coefficients.

| Column | Meaning |
|---|---|
| `weather_years` | historical years whose weather was used |
| `median_annual_peak_mw` | median over weather years of the year's highest daily peak |
| `peak_1in10_mw` | 1-in-10-year peak: 90th percentile of the annual maximum peaks |
| `median_winter_peak_mw` | median of each year's highest December–February daily peak |
| `days_above_today_1in10` | average days per year above today's (0 °C) 1-in-10-year peak |
| `peak_1in10_change_mw` / `_pct` | change in the 1-in-10-year peak vs. 0 °C |
| `median_winter_peak_change_mw` / `_pct` | change in the median winter peak vs. 0 °C |
| `transmission_capacity_change_pct` | illustrative loss of transmission capacity at that warming (0.68% per °C; Meier et al. 2024) |

## peak_growth_per_year.csv
From `scripts/projections.py`. Turns the warming scenarios into a rate per year: the growth of
the 1-in-10-year peak per 1 °C (slope of the M5 or M1 projections over +1 to +3 °C) times the
June–August warming rate already observed at the zone's station. This is the growth of the
peak load itself from warming alone, with today's grid; required capacity would be higher
once the reserve margin is added. `_lo` / `_hi` = 2.5th–97.5th percentiles over the 1,000
coefficient draws (model uncertainty only, not uncertainty in the warming rate; compare the
two `warming_period` rows to see how much the rate matters).

| Column | Meaning |
|---|---|
| `warming_station` | station whose observed summer warming is used (LaGuardia, Islip, Syracuse) |
| `warming_period` | years over which the warming rate is measured (1964–2025 or 1997–2025) |
| `summer_warming_c_per_decade` | Sen's slope of the June–August mean temperature, °C per decade |
| `peak_1in10_today_mw` | today's 1-in-10-year peak (0 °C scenario), MW |
| `peak_1in10_mw_per_c` | growth of the 1-in-10-year peak per 1 °C of warming, MW |
| `peak_growth_mw_per_year` | `peak_1in10_mw_per_c` × warming per year = MW of peak growth per year |
| `peak_growth_mw_per_decade` | the same per decade |
| `peak_growth_pct_per_decade` | peak growth per decade as % of today's 1-in-10-year peak |

## mesonet_comparison.csv
Robustness check, 2018–2025: the same models refitted with weather from one airport
(`version` = Airport) or from the average of several NYS Mesonet stations in the zone
(`version` = Mesonet, stations listed in `stations`). Balance points and sensitivities use
2018–2025; the test columns train on 2018–2022 and test on 2023–2025.
`r_squared_full_period` is R² for 2018–2025; `test_top5pct_days_rmse_pct` is the top-5%-day
RMSE as % of those days' mean peak. Other columns are defined as above.

## mesonet_zone_stations.csv
Mesonet stations averaged for each zone: location, `elevation_m`, `first_valid_utc` (first
hour with data) and `pct_hours_complete` (share of hours with valid temperature).

## climate_annual_metrics.csv
From `scripts/climate_trends.py`. One row per NOAA station × year.

| Column | Meaning |
|---|---|
| `n_days`, `n_hours`, `n_jja_hours` | days / hours / June–August hours with valid data |
| `cdd_c` | cooling degree days, base 18.3 °C (65 °F), in °C-days (×1.8 for °F-days) |
| `hdd_c` | heating degree days, base 18.3 °C |
| `hot_days` | days with maximum temperature ≥ 90 °F (32.2 °C) |
| `warm_nights` | days with minimum temperature ≥ 68 °F (20 °C) |
| `tmean_c` | annual mean of daily mean temperature |
| `humid_hours` | hours with dewpoint ≥ 70 °F (21.1 °C) |
| `jja_dewpoint_c` | mean June–August dewpoint |

Years with fewer than 345 valid days (or 90% of hours) are left blank.

## climate_trends.csv
Trend test for each station × metric × period.

| Column | Meaning |
|---|---|
| `period`, `n_years` | years tested and how many had valid data |
| `period_mean` | mean of the metric over the period |
| `sen_slope_per_decade` | Sen's slope (median of all pairwise slopes), in the metric's units per 10 years |
| `mk_tau` | Mann–Kendall tau (−1 to 1; strength and direction of the monotonic trend) |
| `mk_p` | Mann–Kendall p-value |
| `trend` | `increasing` / `decreasing` if p < 0.05, otherwise `no trend` |

## dewpoint_check_summary.csv and dewpoint_check_monthly.csv
From `scripts/check_dewpoint.py`. Monthly mean dewpoint differences (°C) between station
pairs. The two "− Central Park" series are deseasonalized (each calendar month's average
difference removed); the airport-vs-Mesonet series (QUEE/MANH = mean of the Queens and
Manhattan Mesonet sites; STON = Stony Brook) are raw differences. The summary gives the mean
(`mean_diff_c`) and standard deviation (`std_c`) of each difference by period or year.
