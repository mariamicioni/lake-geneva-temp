# Data card: Lake Geneva Temperature Forecast

What is in the data, in which units, and what happens with gaps. (Recommended in the MLOps HS26 Block 1 lecture: "document column names, dtypes and missing-value handling in a DATACARD.md".) First written on 27.10.2026, updated for MS3 until 01.12.2026. Data types in `features.parquet`: the index `date` is a date (datetime64), the two reading counts are whole numbers (int64), the ten features and the label are decimal numbers (float64).

## The feature table
- **File:** `data/features/features.parquet` (Parquet, versioned with DVC), built by `src/lakegeneva/features/build_features.py` with the shared definition in `src/lakegeneva/common/features.py`.
- **One row = one issue day D**, a Swiss calendar day (Europe/Zurich, with summer time). The forecast for the mean of D+1 uses the data from before 18:00 on D and is ready after the evening job (see "Time").
- **Index `date`:** the day D (from 31.12.2015). 3,954 rows on 27.10.2026, one more every day; 1,009 rows have all features and a label (from 21.01.2024).

| Column | Unit | Meaning | Measured or made before 18:00 on D? | Empty when |
|---|---|---|---|---|
| `n_readings_d0` | count | water temperature readings of D before 18:00 (108 on a normal day, 102 or 114 on a clock-change day) | yes | never (0 if there is none) |
| `water_mean_d0` | °C | mean water temperature of D from 00:00 to 18:00 | yes | fewer than 90 of the 108 readings before 18:00 |
| `water_last` | °C | the last reading before 18:00 (also the persistence baseline) | yes | as above |
| `water_mean_3d` | °C | mean of all readings of D-2 and D-1 (whole days) and of D until 18:00 | yes | as above, or no readings on D-1 or D-2 |
| `water_trend_3d` | °C | `water_mean_d0` of D minus `water_mean_d0` of D-3 (the same hours on both days) | yes | fewer than 90 readings before 18:00 on D or on D-3 |
| `flow_mean_d0` | m³/s | mean discharge of D until 18:00 | yes | as for `water_mean_d0`, or no discharge reading before 18:00 |
| `air_temp_fc_d1` | °C | mean air temperature of D+1, from the 48-hour-old forecast | yes (made at least 48 h before) | fewer than 20 complete forecast hours for D+1 |
| `sunshine_fc_d1` | h | hours of sunshine of D+1 (hourly seconds summed, / 3600) | yes | as above |
| `wind_max_fc_d1` | km/h | strongest hourly wind of D+1 | yes | as above |
| `wind_sw_fc_d0` | km/h | mean south-west part of the wind of D: speed × cos(direction − 225°) per hour, then the mean; positive for wind from the south-west, negative for the bise (north-east) | yes (a forecast, not a measurement) | fewer than 20 complete forecast hours for D |
| `wind_sw_fc_d1` | km/h | the same for D+1 | yes | fewer than 20 complete forecast hours for D+1 |
| `n_readings_d1` | count | readings of D+1 (144, or 138/150 on a clock-change day) | no (belongs to the label) | never (0 while D+1 has not started) |
| `label_water_mean_d1` | °C | **the label**: mean of all readings of D+1 | **no**: measured tomorrow, never a feature | fewer than 120 readings of D+1, or D+1 not over yet |

## Raw files (`data/raw/`, versioned with DVC)
| File | Source | One row per | Time column | Written by |
|---|---|---|---|---|
| `water_2606_10min_<start>_to_<end>.csv` | BAFU Data Platform, 10-minute means of water temperature (WT) and discharge (Q) | 10 minutes | `time_utc` | `ingest_water.py --start` (backfill) |
| `water_2606_fetched_<date>.csv` | the last 7 days: BAFU from 27.10.2026, before that existenz.ch | 10 minutes | `time_utc` | `ingest_water.py` (daily) |
| `water_2606_backfill_2026-08-28_to_2026-09-29.csv` | existenz.ch, the first 32-day download (29.09.2026) | 10 minutes | `time_utc` | an early version of `ingest_water.py` |
| `bafu_2606_daily_<start>_to_<end>.csv` | BAFU daily means (days in UTC+1 all year) | day | `date` | `ingest_bafu.py` (context only, not used by the features) |
| `weather_geneva_prev2_<start>_to_<end>.csv` | Open-Meteo Previous Runs: for every hour the forecast made 48 hours earlier (`*_previous_day2`) | hour | `time_utc` (older files: `time_local`, see "Time") | `ingest_weather_runs.py` |
| `weather_geneva_single06_<start>_to_<end>.csv` | Open-Meteo Single Runs: the ECMWF IFS run started at 06:00 UTC on each day, 48 hours | run and hour | `run_utc`, `time_utc` | `ingest_weather_single.py` (for a comparison in MS3, not a feature yet) |
| `weather_geneva_fetched_<date>.csv` | Open-Meteo Forecast API: the newest forecast at the download | hour (72) | `time_utc` (older files: `time_local`) | `ingest_weather.py` (audit copy, never a feature: downloaded after 18:00; a night can be missing, with a warning in the run, if the download failed) |
| `bafu_2606_2026-09-29.csv`, `.json` | the first test download (29.09.2026) | | | not used |

Units in the raw files: `water_temp_c` °C, `flow_m3s` m³/s, `temperature_2m` °C, `sunshine_duration` seconds of sun in the hour (0-3600), `wind_speed_10m` km/h, `wind_direction_10m` degrees the wind comes from (0 = north, 90 = east, 225 = south-west). A missing value is an empty cell, never 0.

## Time
- **All raw times are UTC** (`time_utc`); `features.py` converts them to Europe/Zurich with summer time.
- **Old weather files** (downloaded before 27.10.2026) have `time_local`: Open-Meteo had shifted all hours by the UTC offset that was valid at the download (+1 h in winter, also for summer days). `load_weather()` undoes this with the download time `fetched_at_utc`.
- **The 18:00 cutoff** is applied to the time stamp of each reading, not to the time the job runs: a late run uses the same rule. It does not always give the same table, because readings can arrive late: the row of 13.11.2026 had 102 readings and a mean of 12.240 °C at the first run (version `157a1d5`) and 108 readings and 12.257 °C in a later version (`8ac3b60`, 25.11.2026); its flow mean moved from 192.5 to 198.5 m³/s. So the test results use rows as they were completed later, and on 6 of 16 evenings (11.–26.11.2026) the first run did not yet have the row of the evening (see "Gaps and rules"). It is a cutoff for the data, not the time the forecast is ready: the readings from just before 18:00 are only published about 1.5 hours later, so the forecast comes after the evening job (20:00 Swiss winter time, 21:00 summer time at the earliest). Training and the live forecast use the same 18:00 rule; the training rows can hold readings that arrived after the evening run.

## Gaps and rules
- **Water history (BAFU, 2016-2026):** no day below 120 readings (checked on 27.10.2026); BAFU's history is checked and complete.
- **Live data:** existenz.ch had days with only 10-12 readings (five Sundays in August/September 2026). Hence the rules: the label needs at least 120 of 144 readings, the features at least 90 of the 108 readings before 18:00, a forecast day at least 20 of its 24 hours (all 83 %).
- **A second run on the same day:** a raw file is never overwritten. If a file name is already taken, the new download gets its own file (`<name>_run02.csv`, `_run03` ...), so an answer with gaps cannot destroy the values of the first download (`src/lakegeneva/common/raw_files.py`).
- **The same reading in several files:** for each column the newest copy wins (water: the file later in name order, which is the newest daily download; weather: the newest download time), but an empty cell never replaces a value. BAFU and existenz.ch differ by less than 0.01 °C on average.
- **Extra flow readings from existenz.ch:** its files hold one extra reading per day at 22:55 UTC, with a flow but no temperature (28.08.-25.10.2026). They stay in the data: they move `flow_mean_d0` by at most 1.6 m³/s on 53 days and change no temperature feature and no label (checked on 31.10.2026).
- **BAFU's newest 10-minute values are about 1.5 hours old** (measured on 27.10 and 30.10.2026), so the daily job runs at 19:00 UTC, well after the cutoff. Some evenings the readings of the day come later and with gaps (11.–26.11.2026: 6 of 16 evenings had fewer than 90 readings before 18:00 at run time, all 6 reached 108 later), so a catch-up run at 03:00 UTC runs the pipeline again if the evening was not on time. Both scheduled runs check this first on the newest commit, so the second one does nothing after an on-time first one. A night can still get a second data version (a delayed evening and then a catch-up); the tag stays on the first version of each issue day.
- **Weather history:** the 48-hour-old sunshine and wind exist from 20.01.2024 13:00 (air temperature from 2022). The 06:00 UTC single runs exist from 10.08.2024; one run is missing in the archive (05.08.2025), and the runs of 06.-09.08.2025 have no sunshine or no wind at all (checked on 14.11.2026), so their days get no single-run features; the first hour of every run has no sunshine value.
- **Weather features from the 06:00 UTC runs** (only for the comparison in `experiments.py`, not in the feature table): for day D the run of D (published at about 12:00 UTC, before 18:00), never the run of D+1; the night hours of D before 06:00 UTC come from the run of D-1 (`single_run_weather_features()` in `features.py`).
- **Clock-change days** have 23 or 25 hours (138 or 150 readings) and count as complete.
- **Impossible values:** water temperature outside 0 to 35 °C or flow outside -50 to 1500 m³/s becomes an empty cell, with a warning in the log (`load_water()` in `features.py`). The limits are wide on purpose: on 01.11.2026 no raw reading was outside them (4.6 to 27.7 °C, -14.9 to 642.9 m³/s), so the rule changes no table today. 22 raw flow readings are negative, and they stay in the data.
- **A table that is too old:** `check_fresh.py` looks at the row of the issue day D for the service evening S (the day of the newest scheduled start of the daily job, 19:00 UTC, before the check runs). D is the newest day up to S with at least 90 readings before 18:00; rows after S do not count. D = S: on time. D = S − 1: "delayed", a warning in the run summary, still green (S had fewer than 90 readings before 18:00 when the job ran, so the inputs for the forecast of S + 1 are missing; the row of D forecasts S). No D, D older than S − 1, or a missing feature in the row of D: the daily job turns red.
- **Extreme but real values:** `water_trend_3d` goes from -11.5 °C (upwelling after south-west wind, 5-8 July 2025) to +9.6 °C (June 2024).

## Versions
- One Git commit of `data/raw.dvc` and `data/features.dvc` = one data version. The daily job commits them as `github-actions[bot]`, usually once a night (twice when the evening run was late and the catch-up run builds again); `data-v1` (27.10.2026) is the first tag.
- **Issue day D of a version:** the newest day whose readings before 18:00 are complete (at least 90 of 108, the rule of the water features); `issue_day()` in `features.py`. It does not depend on when the job runs. For every version committed after this rule (November 2026), the commit message says `chore(data): daily update D` and the commit gets the tag `data-D`. A tag never moves: if a later version has the same issue day (its newest day was not complete yet; once in the 14 versions up to 25.11.2026), its message names D, but the tag stays on the first version of that day. Before, the message carried the date of the commit, which was not the issue day in any of the 14 versions from 12.11. to 25.11.2026 (one to two days too late, checked on 25.11.2026).
- Get an older version: `git checkout <commit or tag>`, then `dvc checkout` (or `dvc pull`). Or, without changing the checked-out data: `load_features("<tag or commit>")` in `src/lakegeneva/common/feature_store.py` (it runs `dvc get --rev`), e.g. `train.py --data-version data-v1`.
- Every MLflow run logs the version it was trained on: `data_md5` (the hash in `data/features.dvc`) and `data_commit` (all runs), `features_md5` (the md5 of the table that was read, from the runs of `f09c756` on, 14.11.2026) and `data_tag` (every data tag whose pointer has the same hash, e.g. `data-v1`; "none" if the version has no tag), with the trend factor of the target baseline (both from the code of 24.11.2026 on) and the event count (from 26.11.2026, `1a0bce4`). The first scheduled retrain with all of them is the one of 30.11.2026 (model version 6, tag `data-2026-11-29`); the 11 runs before it have no `data_tag`. A model is registered only if this version is proven: DVC's list confirms the table, and a commit or tag gives it back. In a shallow clone (`git clone --depth 1`) Git sees only the tags that were fetched, so `data_tag` can miss a tag there; the workflows fetch the full history and all tags.
