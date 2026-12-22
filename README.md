# Lake Geneva Temperature Forecast

**Live page: <https://lake-geneva-page-439274751636.europe-west6.run.app>** (public, no login, online until at least 17.01.2027). It shows the newest forecast, the errors so far and how many forecasts came on time. After a quiet time the first visit takes some seconds.

The goal: predict tomorrow's mean water temperature of Lake Geneva at Geneva (BAFU station 2606, Rhône at Genève Halle de l'Île, where the lake drains). The forecast is made every evening from the data measured before 18:00 and compared with persistence ("tomorrow = the temperature now"). All three pipelines run by themselves in the cloud: features and forecast every evening, training every Monday. The page only shows what they publish.

Built as the MLOps HS26 semester project (HSLU) with the Feature / Training / Inference (FTI) pipeline architecture.

![FTI architecture](docs/architecture.png)

*Architecture from the proposal. Changed in MS2: the live water data comes from the BAFU Data Platform (existenz.ch only as fallback, no LINDAS); the features use the 48-hour-old forecast, the Single Runs only for a comparison.*

## Status
- [x] MS1 – Proposal (`docs/proposal.pdf` is the repository version of 02.10.2026; the reviews used the version submitted on ILIAS)
- [x] MS2 – Feature pipeline (summary and response to the MS1 reviews: `docs/ms2_summary.pdf`)
- [x] MS3 – Training pipeline (summary and response to the MS2 reviews: `docs/ms3_summary.pdf`)
- [ ] MS4 – Live system

## Goal and success criterion
Every evening on day D the model predicts the mean water temperature of D+1 from the data before the 18:00 cutoff. BAFU publishes its readings about 1.5 hours late, so the forecast is ready after the evening job, not at 18:00 itself: at 20:00 Swiss time in winter and 21:00 in summer at the earliest (3 to 28 hours ahead), and later when GitHub starts the job late (around midnight in late October 2026). This changes the "18:00" of the proposal. A forecast at 18:00 sharp would only have the readings until about 16:30, and persistence would be about 4 % worse (checked on 30.10.2026).

The model succeeds if its MAE is **at least 20 % lower than the MAE of the target baseline, on the same days**:
- **Main target:** the 677 test days from 21.01.2025 to 28.11.2026 (the days D on which the forecast is made; the last one is for 29.11.2026). The last day is fixed (`TEST_END` in `settings.py`, MS3 editorial point B1): it is the last test day of the MS3 report, so the rule for it looks at no result. The days after it are a series of their own ("after the test" in the tables, `after_test_…` in MLflow): shown with the same measures, but no target is judged on them. For each test day the model is trained again on the earlier days whose label is already known at 18:00 of that day (walk-forward evaluation in MS3). The day just before is not used, because its label is the mean of the test day itself. The first year with all features (21.01.2024–20.01.2025, 366 days) is for validation: it is used to choose the model settings and the target baseline and never counts for the target. The same rule holds there: both use the validation days up to 19.01.2025, whose labels are known at 18:00 on the first test day.
- **Target on the big-change days:** the test days on which tomorrow's mean differs by more than 0.8 °C from today's last reading before 18:00. On these days persistence fails. They come in streaks, so they are fewer separate events than days: with the data version `data-2026-11-29` the 104 big-change test days are 59 events (runs of consecutive days; 34 single days, the longest run 7 days), counted by `count_events()` in `baselines.py`. Their bootstrap intervals use blocks of 7 calendar days, not of 7 rows.
- **Reported, not a target:** October–January (193 test days in `data-2026-11-29`; only 10 of them are big-change days, too few for a target; the results are in the table of the training pipeline) and the live period October 2026 – January 2027 (monitoring in MS4).

The **target baseline** is trend-adjusted persistence: the last reading before 18:00 plus a factor times the 3-day trend. The factor was chosen once, on the 365 validation days only, as the one with the lowest MAE, and then frozen (commit `52c68e5`, 24.11.2026, MS2 review point B1; `TREND_FACTOR` in `settings.py`). Before, the target used the better of plain and trend-adjusted persistence on the test days themselves, so it could switch as new test days came in.

| Validation days (21.01.2024–19.01.2025) | MAE |
|---|---|
| plain persistence (factor 0) | 0.506 °C |
| factor 1/3 (one day of the trend, suggested in the MS1 reviews) | 0.746 °C |
| **factor −0.075** (lowest MAE, frozen) | **0.495 °C** |

The factor is negative: tomorrow tends to move a little against the 3-day trend. Its gain over plain persistence on the validation days is small (95 % interval −0.0245 to −0.0001 °C), and it was fitted on those same days, so it is no proof that it is better on new days. It is a fixed choice: the target never switches back to plain persistence, also where persistence is better on the test days (all test days: 0.524 against 0.529 °C). Plain persistence stays in every table, for comparison.

| Test days (21.01.2025–28.11.2026, 18:00 cutoff) | Days | Persistence MAE | Target baseline MAE | Target MAE (−20 %) |
|---|---|---|---|---|
| all test days | 677 | 0.524 °C | 0.529 °C | ≤ 0.423 °C |
| change > 0.8 °C | 104 (59 events) | 1.919 °C | 1.889 °C | ≤ 1.511 °C |
| October–January (reported) | 193 | 0.294 °C | 0.324 °C | (0.259 °C) |

Numbers of the data version `data-2026-11-29`, the data of the champion model version 6 (30.11.2026). In MS2 and MS3 every new day added one test day, so the numbers moved a little and the verdict could change only because of the days that are counted (14.11.2026: 661 test days, target 0.424 °C; 27.10.2026, in the MS2 summary, with the old rule: 643 test days and a target of 0.425 °C). Since MS4 the test period ends on 28.11.2026, so new days no longer move these numbers (only a corrected old reading still could), and changes made in MS4 are decided on the validation year only. `python src/lakegeneva/common/baselines.py` recomputes them with 95 % bootstrap intervals [8] (blocks of 7 calendar days) and fits the factor again as a check. The criterion changed since the proposal; `docs/ms2_summary.pdf` explains why (MS1 review points A1, A2/B2, B3).

## Related work and what is different here
- **KTH ID2223 2025/26, "Water Temperature at Södertälje"** [10]: predicts the water temperature at bathing sites in Södertälje from municipality open data and Open-Meteo forecasts.
- **Another HS26 project** forecasts river water temperature with existenz.ch and Open-Meteo (named in the MS1 editorial summary).
- **Eawag's Alplakes** [11] publishes physics-based simulations of Lake Geneva; a comparison is an optional extra for MS4.

What is specific here: the outflow of a large lake. Its huge heat store makes persistence very strong, but strong south-west wind pushes the warm surface water away from Geneva and cold deep water comes up (upwelling): from 5 to 8 July 2025 the outflow cooled from 26.0 °C to 14.5 °C in three days, after south-west wind of 9-13 km/h. Hence ten years of official 10-minute data, a south-west wind feature from forecasts that existed before 18:00, and a success target on the big-change days.

## Data sources
- **Water:** FOEN/BAFU hydrology data (water temperature and flow, 10-min resolution) from the official [BAFU Data Platform](https://data.bafu.admin.ch), the same source as the training history (backfill: 10-min values and daily means back to 2016). Fallback when BAFU does not answer: the same readings via [api.existenz.ch](https://api.existenz.ch) (the main source until 27.10.2026).
- **Weather:** [Open-Meteo](https://open-meteo.com). The features use the Previous Runs API [6]: for every hour, the forecast made 48 hours earlier, which always existed before the 18:00 cutoff (complete from 20.01.2024). For a comparison in MS3, the daily job also saves the forecast of the ECMWF IFS run started at 06:00 UTC (Single Runs API [9]: published by about 12:00 UTC, so also before the cutoff; archived from 10.08.2024), and the newest forecast as an audit copy. All weather times are saved in UTC and converted to Swiss time with summer time in `features.py` (Open-Meteo's own "Europe/Zurich" uses one fixed offset for a whole download).

## The feature pipeline
Every evening (`.github/workflows/feature-pipeline.yml`, 19:29 UTC):
1. `dvc pull` gets the current data version from the bucket.
2. The download scripts add the newest water readings and forecasts to `data/raw/`. The water download and the two archived forecasts always cover the last 7 days, so a missed day is filled in. The newest forecast (audit copy) covers only today and the next 2 days. The model does not use it, so if its download still fails after 3 tries (Open-Meteo timeouts on 14.11, 23.11 and 30.11.2026), the job stays green and leaves a warning "Audit copy missing" in the run summary; that night's audit copy is then missing for good. A failed download of the data the model uses still turns the job red. Each weather download first compares the units that Open-Meteo names in its answer with the expected ones (°C, seconds, km/h, degrees); with another unit it stops and saves nothing (MS3 editorial point A3). The answer must also have exactly the hours that were asked for, and every value must be a number or empty. Otherwise the download tries again, and such an answer is never saved. No script overwrites a file: a second run on the same day writes its own file.
3. `build_features.py` rebuilds the whole daily feature table with the one shared feature definition in `src/lakegeneva/common/features.py` and saves it as `data/features/features.parquet`. A water or weather value that cannot be real, like an air temperature of 280 °C, counts as missing, and so does a finished weather feature outside its limits (`PLAUSIBLE_WATER`, `PLAUSIBLE_WEATHER` and `PLAUSIBLE_FEATURES` in that file). The evening check, the training and the gate look at the limits of all ten features once more, so a damaged table cannot bring an impossible feature into a forecast or a model.
4. `dvc push` stores the data in the bucket, and the job commits the two pointer files: a new data version, usually one per night (a second one when the evening run was late and the catch-up builds again). The version is named after its issue day D, the newest day whose readings before 18:00 are complete (`issue_day()` in `features.py`, printed by `build_features.py`), not after the time of the run: GitHub often commits after midnight. The commit message is `chore(data): daily update D`, and `tag_data.py` tags the commit `data-D`, but only if that commit stores exactly the pointer this run built. The commit and the tag are pushed together (`git push --atomic`): both arrive, or neither. A tag never moves: if a later version has the same issue day (the newest day was not complete yet), the tag stays on the first one.
5. `check_fresh.py` checks the row of the issue day D for the evening S that the run is for (the day of the newest start of an evening, 19:00 UTC, also when GitHub starts after midnight). D is the newest complete day up to S; rows after S, like tomorrow's weather-only row, do not count. D = S is on time. D = the day before S is "delayed": the step stays green but shows a warning in the run summary, because S had fewer than 90 readings before 18:00 when the job ran, so the inputs for the forecast of S+1 are missing (6 of the 16 evenings 11.–26.11.2026, with 66 to 84 readings; all 6 days reached 108 readings in a later download; the other 10 evenings were on time). The job turns red if there is no D, if D is older, or if the row of D misses a feature or has an impossible one, so a source that keeps sending old data does not stay unnoticed (MS2 review point A2; before, it only checked that some complete row was at most 2 days old). The live forecast in MS4 will need D = S.

A catch-up run later in the night (03:29 UTC, MS2 review point E4) gives a late evening a second chance. In its first three nights GitHub started it only at 11:11 to 12:42 UTC (28.–30.11.2026), around midday of the day that is forecast, and each time it found the evening on time and did nothing. Every scheduled run, the evening one and the catch-up, first takes the newest commit of `main` (not the commit that started it: a run that waited behind the other one must see its data), gets only the stored table and asks `check_fresh --require-on-time` whether the last evening is on time. If yes, it ends there. GitHub starts both runs hours late and in any order, so whichever comes second does nothing when the first one was on time. If not (delayed, missing or broken), steps 1–5 run on exactly that commit; a new issue day gets its own tag, the same issue day keeps the tag of its first version. A manual run always runs the pipeline, or with `catch_up` ticked ("Run workflow") it checks first like a scheduled run. Started that late, it would come too late for the forecast of that evening; for the live forecast in MS4 the time will be fixed with this experience. To check an old data version for its own evening, give its table and evening: `uv run --locked python -m lakegeneva.features.check_fresh --table <file> --service-day <S>`.

The rules that prevent leakage: every day is a Swiss calendar day (with summer time); the water features use only readings before 18:00 Swiss time, the weather features only forecasts made 48 hours earlier; the label (tomorrow's mean) needs at least 120 of the 144 readings, and tomorrow must be over. All columns, units and gap rules: [`DATACARD.md`](DATACARD.md).

## The training pipeline
Every Monday (`.github/workflows/retrain.yml`, 06:37 UTC), or by hand. A run that starts on its own first checks whether the champion was already promoted in the same Swiss calendar week (`week_check.py`); if so, it stops without training, so a second automatic start does not register a second version after a promotion (after a gate error or a refusal it trains again, on purpose). A run started by hand always trains:
1. `dvc pull data/features.dvc` gets the newest feature table from the bucket. Training never reads the raw files. It reads the table only through `load_features()` in `src/lakegeneva/common/feature_store.py`, the one read path that the live forecast will also use in MS4.
2. `check_fresh.py` stops the job unless the row of the issue day D is ready for the newest evening (on Monday morning: Sunday, or Saturday if Sunday had too few readings before 18:00 when its job ran), so an old table is never trained on or registered. If GitHub started the retrain after 19:00 UTC, the newest evening would be Monday's: then a Sunday that is still delayed turns the job red, although the same table passes before 19:00 UTC (found in the review of 01.12.2026; it has not happened yet, the latest start was 17:41 UTC; to be fixed in MS4).
3. `train.py` chooses the one setting of the model on the validation year. Then it tests the model day by day: for each test day a new model is trained only on the earlier days whose label was known at 18:00 (walk-forward). The test days end on 28.11.2026; the later days are forecast in the same way, but they have their own row in the result.
4. The model for the live forecast is trained on all days with a known label.
5. `track.py` logs the run to MLflow on DagsHub: the git commit, the data version, the settings, the test results and the model. The data version is the hash in `data/features.dvc` (`data_md5`), the commit that stored it (`data_commit`), its data tag if it has one (`data_tag`), and the md5 of the table that was really read. The DVC version is claimed only if that md5 is in DVC's list of the version, and a model is registered only on such a proven version (otherwise the runs are logged, but nothing is registered and the run is red). So every registered model points to exactly one data version. `data_tag` and the trend factor of the target baseline are logged from the code of 24.11.2026 on, the event count from 26.11.2026 (`1a0bce4`); the first scheduled retrain with all three is the one of 30.11.2026 (version 6). The full model is registered as a new version of `lake-geneva-temp`. It is always the candidate, because its validation MAE is lower: on 30.11.2026 0.576 against 0.581 °C for the water-only model. The water-only model is trained next to it on the same rows only as a comparison (the ablation of MS1 review point B2) and is never registered. In the winter months it is the better one (see "In winter the weather features hurt" below).
6. The alias `champion` (the model that the live forecast will load in MS4) moves to the new version only if it passes the gate (`gate.py`). The gate scores no test day: no check uses the label value of a test day (G5 only looks at the date of the newest label), so no test-day result decides a promotion. It checks the version as it was loaded back from MLflow, in five steps:
   - **G1:** on the validation days, the training procedure has a lower MAE than persistence and than row 3 of the table below.
   - **G2:** its validation MAE is at most 0.005 °C above the champion's, on exactly the same validation days and labels (an md5 fingerprint of them is logged with every run).
   - **G3:** on the newest 7 days with all features (no label needed), its forecasts are at most 0.3 °C from the champion's. A normal weekly retrain moves them by about 0.015 °C.
   - **G4:** on the same days, its predicted change is never bigger than 5.30 °C, the largest change before the test period.
   - **G5:** the row of the issue day passes the same check as `check_fresh.py`, and the newest label is at most 5 days old (normal on Monday morning: 3 days) and of a day that is over: a label is the mean of the next day, so it counts only from 23:50 Swiss time on that day, the last reading (the same rule as `features.py`). Also when `train.py` is started by hand without the workflow.

   If a check cannot be done (MLflow does not answer, a number is missing), the answer is no. A version that is not promoted stays registered with one tag per check, and the run turns red so that a person looks at it; if it is fine, the workflow **Promote by hand** (`.github/workflows/promote.yml`, Actions tab, type the version) moves the alias. It shares the concurrency group of `retrain.yml`, so GitHub runs the two one after the other: a promotion or rollback started while a retrain runs waits, and the retrain can never overwrite it. (The gate also reads the alias again right before it moves it.) The gate guards against breakage (a bug, changed old data, a broken feature, a wrong model). It does not prove that a new version is better on new days: that is the job of the monitoring in MS4. A small loss passes: a version whose forecasts were all 0.25 °C too low would pass all five checks (tried in the review of 30.11.2026), because G1 and G2 test the training procedure and not the registered model, G3 allows 0.3 °C, and no check scores the registered model on days after January 2025. G3 and G4 see only the newest 7 days, so a fault that shows only in another season (for example only on warm days) also passes in winter (review of 01.12.2026). Versions 1–3 (14.–16.11.2026) passed the first gate, which compared the model with persistence on the test days; the five checks replaced it on 20.11.2026 (`f140a43`), so these versions have no tag per check. G1 and G2 measure the training procedure on the validation days, where alpha was also chosen, so they find regressions but are no independent proof of quality. On the validation days alone the model is not clearly better than persistence (95 % interval −0.062 to +0.002 °C on 274 days).

The model is a Ridge regression [13]. It predicts tomorrow's change (tomorrow's mean minus the last reading before 18:00), and the forecast is the last reading plus that change. This last step is one shared function in `src/lakegeneva/common/forecasting.py`: the walk-forward test uses it, and the live forecast (MS4) will use it on the champion, so the tested forecast and the live forecast are the same code (no training-serving skew). The registered model itself returns the change; its MLflow signature names the output `change_degC`.

Results on the 677 test days (21.01.2025–28.11.2026), every row on the same days (`experiments.py` on the data version `data-2026-11-29`, the data of the champion version 6; rows 2 and 5 are also the numbers logged in its MLflow run, row 4 in the water-only run of the same retrain):

| | MAE, all test days | MAE, change > 0.8 °C (104 days, 59 events) | MAE, October–January (193 days, reported) | One training |
|---|---|---|---|---|
| 1 Persistence: the last reading before 18:00 | 0.524 °C | 1.919 °C | 0.294 °C | none |
| 2 Trend-adjusted persistence, factor −0.075 (the target baseline) | 0.529 °C | 1.889 °C | 0.324 °C | none |
| 3 Persistence plus the average change so far | 0.468 °C | 1.758 °C | 0.302 °C | none |
| 4 Ridge, water features only | 0.439 °C | 1.613 °C | 0.251 °C | about 4 ms |
| 5 Ridge, all features (the registered model) | 0.437 °C | 1.533 °C | 0.263 °C | about 4 ms |
| Target: 20 % below row 2 | ≤ 0.423 °C | ≤ 1.511 °C | (≤ 0.259 °C, not a target) | |

What the numbers say:
- **Clearly better than both baselines, but the point estimates miss both targets.** Against the target baseline (row 2) the model is 17.5 % better on all test days (95 % interval of the difference: −0.125 to −0.061 °C) and 18.8 % better on the big-change days (−0.449 to −0.276 °C). It misses the two targets by 0.0135 and 0.0219 °C. These intervals compare the model with the target baseline itself, so they show that it is better than the baseline; they do not say how sure the miss of the 80 % line is. Against plain persistence (row 1) it is 16.6 % and 20.1 % better.
- **Most of the gain is one number.** The last reading before 18:00 is an afternoon value: on average it is 0.31 °C warmer than tomorrow's mean. Row 3 corrects this without any feature and already gains 11 %. Against row 3 the model gains 6.6 % on all test days and 12.8 % on the big-change days (intervals −0.046 to −0.015 °C and −0.272 to −0.186 °C).
- **The weather features help on the big-change days** (MS1 review point B2). There the full model is 0.080 °C better than the water-only model (−0.120 to −0.049 °C). They also help in most summer months and hurt in winter (question 6, next point), so over all test days there is no clear difference (−0.013 to +0.009 °C).
- **In winter the weather features hurt** (question 6 of `experiments.py`, found in the review of 30.11.2026; by the month of the day that is forecast). From October to January the full model gets 0.263 °C: better than persistence (0.294 °C, but not clearly: −0.083 to +0.012 °C), above the 80 % line of that window (0.259 °C), and behind the water-only model (0.251 °C, not clear: −0.010 to +0.033 °C). From December to February it is clearly worse than plain persistence, on the 128 test days (+0.033 °C, interval +0.006 to +0.062 °C) and on the 51 winter days of the validation year (+0.040 °C, +0.006 to +0.082 °C; forecasts for 01.12.2024–20.01.2025: the validation year ends there, and its February 2024 has no forecast, because a model needs 90 earlier rows first). The water-only model is not worse than persistence there (−0.015 and −0.013 °C), so the loss comes from the weather features (full minus water-only: +0.047 and +0.053 °C, both intervals above 0). On the test days the full model loses to persistence in 7 of the 23 months, all of them from November to February (November 2026: 0.325 against 0.319 °C). My guess, not tested: one linear model gives the weather the same weight all year, but in winter the lake is mixed and the weather changes its surface little. The validation year shows the same, so a fix can be decided there: in MS4 I will test a season feature, or the water-only model in winter, on the validation year. Nothing was changed for MS3: the champion stays version 6.
- **All earlier days are used for training.** With only the last 12 months, the error on the big-change days is 1.594 °C instead of 1.533 °C.
- **Retraining every week is enough.** On the validation year alone (question 3 of `experiments.py`), a new model every week and every day give the same error (0.5761 against 0.5763 °C on 274 forecasts, difference −0.003 to +0.003 °C; 1.688 against 1.699 °C on the 63 big-change days), and a model trained only once is clearly worse (0.603 °C, +0.005 to +0.052 °C). The test days show the same: every day, every week or every month 0.437 °C. A model trained only once is a little better over all test days (0.434 °C) but clearly worse on the big-change days (1.636 °C).
- **The fresher forecast is not clearly better** (MS2 review point B2). With the 06:00 UTC run of ECMWF IFS on the same day instead of the 48-hour-old forecast, the error is 0.439 against 0.440 °C on the 671 test days on which both exist: no clear difference (interval of the difference −0.004 to +0.002 °C). On the 104 big-change days (59 events), where it would matter most, there is no clear improvement either: 1.554 against 1.549 °C (−0.001 to +0.011 °C). The validation year has both forecasts on 162 days (the 06:00 UTC archive starts on 10.08.2024), but a model needs 90 earlier rows with both, so only 71 of them get a forecast, 2 of them big-change days: 0.182 against 0.184 °C (−0.006 to +0.002 °C), too few to decide. Two things change at once here: the age of the forecast and the weather model (Open-Meteo's default model mix for the 48-hour-old forecast). So the features stay as they are, because nothing shows a clear gain, and the live forecast in MS4 will use the same 48-hour-old forecast as training.
- **In MS3 the weather point stays Geneva** (review point B2). Question 5 of `experiments.py` (`--lake-point`) compares Geneva with a point on the open lake (46.44 N, 6.49 E, between Morges and Thonon), where the south-west wind pushes the water. It uses the grid cell of the weather model that lies over the water (`cell_selection=nearest` [16]; the API's default takes a cell on land). The lake point instead of Geneva is still one point; Geneva plus the lake's south-west wind would be two. On all days of the validation year, which decide, there is no clear difference: the lake point 0.572 against 0.576 °C (difference −0.011 to +0.003 °C), Geneva plus the lake wind 0.579 °C (−0.008 to +0.012 °C). So we keep Geneva on the overall validation result. But on the 63 big-change days of the validation year (32 events) both lake versions are clearly better: 1.676 and 1.669 against 1.699 °C (−0.035 to −0.011 and −0.047 to −0.016 °C). The test days, which only report, show the same: no clear overall difference for the lake point (−0.006 to +0.004 °C), clearly better on the 104 big-change days (1.500 against 1.533 °C, −0.051 to −0.018 °C), a little worse from October to January (+0.011 °C, +0.000 to +0.023 °C). With 1.500 °C it would meet the big-change target (≤ 1.511 °C on these days), but this was seen on the test days, so it does not count. The lake point is the first candidate for MS4: it changes the daily download and needs a new backfill and a new data version.
- **Which choices used the test days.** Every forecast of the test is made only with labels known at 18:00 of its day (up to D−2). The setting alpha comes from the 274 forecasts of the validation year, the target baseline from its 365 days, and the gate limits from data before the test period: no test day enters them. But three choices were first made by looking at test-day comparisons in `experiments.py`: retraining weekly, training on all earlier days, and keeping the 48-hour-old forecast (review of 30.11.2026). Weekly now also has the validation-only evidence above. For all earlier days against the last 12 months, the validation year cannot compare them: the rows start on 21.01.2024, so on the validation year no training row is older than 12 months and the two settings are the same. For the forecast it has only 71 scored days. So these two are a look back, not a proof; the first new weeks after MS3 are the honest test. One more choice of MS2 used all days with features, the test days too: plain persistence takes the last reading and not today's mean until 18:00, because the last reading is the newest information and was also the better one (`baselines.py`). It defines a baseline, not a setting of the model. The test results also use rows as they were completed later: on 6 of 16 evenings (11.–26.11.2026) the first run did not yet have the row of the evening (see the feature pipeline, step 5, and `DATACARD.md`).

Where to look: the runs and the registered model are public in the [MLflow pages on DagsHub](https://dagshub.com/mariamicioni/lake-geneva-temp.mlflow/) (no login needed). **One worked example, the champion version 6** (the scheduled retrain of 30.11.2026, [run a3649892](https://dagshub.com/mariamicioni/lake-geneva-temp.mlflow/#/experiments/0/runs/a364989288484a78bd43b6d835c1517e)): code `3370ef4`, data commit `27d289f` with the tag `data-2026-11-29`, 677 test days and 104 big-change days (59 events), the model 0.437 and 1.533 °C against the targets 0.423 and 1.511 °C, all five gate checks passed. `train.py --data-version data-2026-11-29 --no-mlflow` with the code of `3370ef4` or later gives the same numbers (checked on 30.11.2026; it needs the bucket key, like `dvc pull`). Without a key, the file `test_forecasts.csv` of that run (tab "Artifacts") holds every test forecast with its truth and the last reading, so the MAE of the model and of persistence can be checked by hand (the target baseline also needs the 3-day trend, which is only in the feature table: the no-key rebuild below gives it). Every run names its git commit and its data version. With these two, `train.py` gives the same numbers again: `git checkout <git_commit>`, fetch the table with `dvc get . data/features/features.parquet --rev <data_commit> -o table.parquet`, then `train.py --features table.parquet --no-mlflow` (with the code from 24.11.2026 on, `train.py --data-version <data_commit> --no-mlflow` does the fetch itself; one tag from `data_tag` works instead of the commit). This needs a data version that can be got back: a commit in `data_commit` (40 characters), or one tag from `data_tag`. Every registered model has one (runs from 24.11.2026 on). A run that was only logged can lack both: with `data_commit` `unknown` or `not committed` and no tag, it cannot be repeated; with `not committed` and a tag, the tag gives the data back. A `git_commit` that ends in `-dirty` means that some file in Git was changed (even only the README), so exact repetition is not guaranteed; GitHub's runs are never dirty. `data_commit` is the newest commit that stores the same pointer; in a shallow clone (`--depth 1`) that can be a later commit than the evening that made the data, with the same table. This was checked on 14.11.2026 in a fresh clone for a run made on GitHub, where all 33 logged numbers were equal to 13 decimal places. The version tag `target_20_percent` says whether both targets are met; `champion` only means that the gate was passed (or, tag `gate`: "promoted by hand", that a person checked it). On GitHub the step that trains, tests and registers takes about 2 minutes (1 minute 54 seconds on 30.11.2026, the whole job 2.5 minutes).

## Where the data lives
Data and models are never stored in Git; Git only holds code, configuration and small DVC pointer files. The only exceptions are small test files in `tests/fixtures/`, so that CI can test without the data: a 4-day sample of real BAFU readings (22 KB) and, in `tests/fixtures/replay/`, one recorded answer of each API of the daily job (168 KB, 27.11.2026, for the image check of MS2 review point A3).
- **Raw data and features (MS2):** versioned with DVC [5]. The files are in the private Google Cloud Storage bucket `gs://lake-geneva-temp-data` (folder `dvc/`); Git holds only the pointer files `data/raw.dvc` (all raw downloads) and `data/features.dvc` (the feature table `features.parquet`, built by `src/lakegeneva/features/build_features.py`). Every commit of the pointer files is one data version. The tag `data-v1` marks the first one: the raw data until 27.10.2026 and the first feature table. Versions committed after this rule (November 2026) are named after their issue day, and the first version with a given issue day gets the tag `data-YYYY-MM-DD` (a later one with the same day keeps the name in its message, but no tag). The versions before are named after the commit date: in the 14 versions from 12.11. to 25.11.2026 that date was one or two days later than the issue day.
- **Get the data** (needs a key of the bucket's service account): see "How to run" below. Without a key, the tests still run on the sample in `tests/fixtures/`, the Docker image still runs the whole pipeline on the last 7 days, and the backfill commands rebuild the whole feature table from the public APIs (see "How to run").
- **Daily update:** the feature pipeline commits the two pointer files as `github-actions[bot]` ("chore(data): daily update D", tag `data-D`, D = the issue day). So every night adds a data version in Git (sometimes two), and from MS3 on every model can name the data it was trained on.
- **Models (MS3):** not in Git either. Every training run and every model version is in MLflow on DagsHub (tracking and registry), see "The training pipeline". Without a DagsHub login (`MLFLOW_TRACKING_URI`, user name and token in `.env`, see `.env.example`) the runs go to a local `mlflow.db` and `mlruns/` (not in Git).

## How to run
Set up and test (Python 3.12 and the exact package versions from `uv.lock`; the tests need no data and no internet):
```bash
git clone https://github.com/mariamicioni/lake-geneva-temp.git
cd lake-geneva-temp
uv sync --locked          # --locked: stop if uv.lock does not fit pyproject.toml
uv run --locked ruff check   # the linter of CI: mistakes and missing type hints (rules in pyproject.toml)
uv run --locked pytest
```
Get the data (needs a key of the bucket's service account; the key path stays in `.dvc/config.local`, which is not in Git):
```bash
uv tool install "dvc[gs]==3.67.1"
dvc remote modify --local storage credentialpath <path to the key>
dvc pull
```
The feature pipeline by hand, the same steps as the daily job:
```bash
uv run python src/lakegeneva/features/ingest_water.py           # water, last 7 days (BAFU, existenz.ch as fallback)
uv run python src/lakegeneva/features/ingest_weather_runs.py    # 48-hour-old forecasts, last 7 days + tomorrow
uv run python src/lakegeneva/features/ingest_weather_single.py  # forecasts of the 06 UTC model runs, last 7 days
uv run python src/lakegeneva/features/ingest_weather.py         # newest forecast (audit copy)
uv run python src/lakegeneva/features/build_features.py         # the feature table data/features/features.parquet
uv run python src/lakegeneva/common/baselines.py                # the two baselines at the 18:00 cutoff
```
All downloads and the table at once (this is what the Docker image starts): `uv run python src/lakegeneva/features/run_pipeline.py`

The training pipeline needs the feature table. Without a key, these three commands rebuild it from the public APIs in about 3 minutes (from 15.01.2024 is enough: the weather features start on 20.01.2024, so earlier days give no training row):
```bash
uv run python src/lakegeneva/features/ingest_water.py --start 2024-01-15
uv run python src/lakegeneva/features/ingest_weather_runs.py --start 2024-01-15
uv run python src/lakegeneva/features/build_features.py
```
Then, or after `dvc pull`:
```bash
uv run python src/lakegeneva/training/train.py --no-mlflow   # train and test day by day, log nothing (about 1 minute)
uv run python src/lakegeneva/training/train.py               # the same, logged to a local mlflow.db and mlruns/ (not in Git)
uv run python src/lakegeneva/training/train.py --data-version data-v1 --no-mlflow   # on an older data version: a data tag or a commit (needs the bucket key and DVC, like dvc pull)
uv run mlflow ui                                             # the local runs and models, at http://localhost:5000
uv run python src/lakegeneva/training/experiments.py         # the table of results above and the experiments, questions 1-4 and 6 (about 2 minutes)
uv run python src/lakegeneva/training/experiments.py --lake-point   # also question 5: a weather point on the lake (downloads it, about 2 more minutes)
uv run --env-file .env python src/lakegeneva/training/train.py   # only with a DagsHub token in .env: log to DagsHub and register
uv run --env-file .env python src/lakegeneva/training/track.py --promote 4   # the same as the workflow "Promote by hand", from the laptop: only when no Retrain run is in progress
```
Question 4 of `experiments.py` (the forecast comparison) also needs the 06:00 UTC runs, otherwise it is skipped: `uv run python src/lakegeneva/features/ingest_weather_single.py --start 2024-08-10` (about 5 minutes). These raw files are not part of the feature table, so `--data-version` does not fetch them: the 671 days above come from the raw files of the same data version (with the bucket key: `dvc get . data/raw --rev data-2026-11-29 -o raw-v6`, then `uv run python src/lakegeneva/training/experiments.py --data-version data-2026-11-29 --raw raw-v6`); older or newer raw files can give a few days more or less. Checked on 30.11.2026 in a fresh clone from GitHub without a key, with the 11-minute backfill below (water from 2016, forecasts from 2022, then `build_features.py`; 625 seconds) and `train.py --no-mlflow`: 3,988 days, 1,043 of them with all features and a label, and 0.437 °C on the 677 test days and 1.532 °C on the 104 big-change days (the champion version 6 on the stored table: 0.437 and 1.533 °C; a few readings were corrected by BAFU later).

Backfill: the same scripts with a start date:
```bash
uv run python src/lakegeneva/features/ingest_water.py --start 2016-01-01
uv run python src/lakegeneva/features/ingest_weather_runs.py --start 2022-01-01
uv run python src/lakegeneva/features/ingest_weather_single.py --start 2024-08-10
uv run python src/lakegeneva/features/ingest_bafu.py --start 2016-01-01   # BAFU daily means (for context)
```
The backfill needs no key, because all these sources are public. The water and the 48-hour-old forecast lines, followed by `build_features.py`, rebuild the whole feature table in about 11 minutes. Checked on 31.10.2026 against the stored table: the same days and the same weather features. The water values differ only between 27.08. and 25.10.2026, because the stored data keeps the existenz.ch copies of those readings, and on the newest two days, because the rebuild ran later. The label differs by at most 0.02 °C, and persistence on the test days is 0.532 °C stored and 0.531 °C rebuilt. Only the daily audit copies of the newest forecast cannot be downloaded again; they stay in the bucket.

With Docker, no key and no data needed: the image runs the whole pipeline with the public APIs. It downloads the last 7 days and builds the table from them (about 10 seconds). The files stay in the container and are deleted with it, so this is a check that the pipeline works:
```bash
docker build -t lake-geneva-features .
docker run --rm lake-geneva-features
```
The same without internet, on saved API answers (what CI runs on every push, MS2 review point A3): `LAKEGENEVA_REPLAY` makes `src/lakegeneva/common/web.py` read one saved answer per API from `tests/fixtures/replay/` (recorded on 27.11.2026, see the README there), and `--network none` switches the internet off. It prints `issue day D: 2026-11-26`:
```bash
docker run --rm --network none -e LAKEGENEVA_REPLAY=/replay -v "$PWD/tests/fixtures/replay:/replay:ro" lake-geneva-features
```
With Docker and the real data (after `dvc pull`): the raw data is mounted read-only and the full table is written to `out/`:
```bash
docker run --rm -v "$PWD/data/raw:/app/data/raw:ro" -v "$PWD/out:/app/data/features" lake-geneva-features python -m lakegeneva.features.build_features
```
On Linux the user in the container must be allowed to write to `out/`: run `mkdir -p out` first and add `--user "$(id -u):$(id -g)"` after `--rm`.

The web page (MS4) on saved example files, no key needed. It has its own image, `Dockerfile.app`, without the packages of the pipelines:
```bash
docker build -f Dockerfile.app -t lake-geneva-page .
docker run --rm -p 8080:8080 -e LAKEGENEVA_APP_DATA=/files -v "$PWD/tests/fixtures/app:/files:ro" lake-geneva-page   # then open http://localhost:8080
```
The page computes no forecast and no score. It shows the files that the pipelines write into the bucket: the published forecasts (`forecasts/`) and the monitoring report (`monitoring/report.json`, replaced after every evening run). The example forecasts are from December 2026, so the page then says that there is no newer one. With the bucket key in `GOOGLE_APPLICATION_CREDENTIALS`, `uv run streamlit run src/lakegeneva/app/page.py` shows the real files at http://localhost:8501. `deploy/page.sh` puts the page on Google Cloud Run (see [deploy/README.md](deploy/README.md)).

## Repository layout
```
src/lakegeneva/
  features/    feature pipeline (ingest, backfill, build the table)
  training/    training pipeline (read the feature table, train, test walk-forward, log and register with MLflow, promotion gate)
  inference/   inference pipeline (load the champion, predict tomorrow, publish the forecast in the bucket)
  monitoring/  scores the published forecasts every evening, and the champion on new days at each retrain
  app/         the public web page (Streamlit): shows the published forecasts and the monitoring report
  common/      shared code: feature definition, the read path of the feature table (feature store), settings.py (every period, threshold and gate limit in one file), baselines, forecast from the model's change, names of the raw files, weather location, check of the weather answers (units, hours, values)
tests/         unit tests (run in CI); fixtures/ holds the small test sample
data/          raw/ and features/ (not in Git: DVC pointer files raw.dvc, features.dvc)
.github/workflows/  ci.yml (ruff + tests + image), feature-pipeline.yml (daily, catch-up at night), retrain.yml (weekly), promote.yml (by hand)
deploy/        Google Cloud: the scheduler that starts the workflows (setup.sh, dispatch.yaml) and the web page on Cloud Run (page.sh)
notebooks/     exploration only
docs/          proposal and milestone summaries
Dockerfile     image of the feature pipeline
Dockerfile.app image of the web page (settings in .streamlit/config.toml)
DATACARD.md    columns, units and gap rules of the data
```

## Where the code comes from
I build this project on what the MLOps HS26 course teaches. When a file follows a course exercise, its header names the source. This table grows with every milestone.

| File | Based on | What I changed |
|---|---|---|
| `.github/workflows/ci.yml` | Block 1 exercise, Part D and the image job of its solution [5] | No training on the real data (the tests train on small fake tables); checks the code with ruff (MS2 review point E5), runs the unit tests, then builds the image without publishing it and runs the whole pipeline in it on saved API answers, without internet (MS2 review point A3) |
| `.github/workflows/feature-pipeline.yml` | Block 1 exercise, Parts A (DVC) and D (CI with uv) [5] | Runs on a schedule; pulls and pushes the data with DVC and commits the pointer files; a catch-up run at 03:29 UTC only if the evening was not on time (MS2 review point E4) |
| `.github/workflows/retrain.yml` | Block 1 exercise, Parts A (DVC) and D (CI with uv) [5]; weekly policy from the SW09 retrain question [14] | Runs every Monday; pulls only the feature table, stops if it is old, trains, logs to MLflow on DagsHub and registers the model (a run on another branch only trains and tests); commits nothing |
| `.github/workflows/promote.yml` | The same setup as `retrain.yml` [5]; a review of this repository (20.11.2026) found that a retrain could overwrite a rollback made while it ran | Written for this project: one concurrency group with `retrain.yml`, the version passed as an environment variable |
| `pyproject.toml`, `uv.lock` | uv dependency management [4]; ruff rules from the ruff documentation [18] | Own package layout under `src/lakegeneva/`; the ruff rules are named in the file, with type hints required in `src/` only |
| `Dockerfile`, `.dockerignore` | Block 1 exercise, Part C (multi-stage image) [5]; `PYTHONUNBUFFERED=1` from the Block 3 exercise [12] | Python 3.12 like the rest of the project, base images and uv 0.13.0 pinned by digest, our package copied to `/app/src`; no model, no HEALTHCHECK/EXPOSE (the feature pipeline is a job, not a web service); the default command runs the downloads and the build, so it needs no key; the real data can be mounted at run time |
| `src/lakegeneva/features/ingest_bafu.py` | BAFU Data Platform API documentation [1] | Written for this project |
| `src/lakegeneva/features/ingest_water.py` | existenz.ch Hydrology API documentation [2], BAFU Data Platform API documentation [1] (fallback and backfill) | Written for this project |
| `src/lakegeneva/features/ingest_weather.py` | Open-Meteo Forecast API documentation [3] | Written for this project |
| `src/lakegeneva/features/ingest_weather_runs.py` | Open-Meteo Previous Runs API documentation [6] | Written for this project |
| `src/lakegeneva/features/ingest_weather_single.py` | Open-Meteo Single Runs API documentation [9] | Written for this project |
| `src/lakegeneva/common/features.py` | The features of my proposal (`docs/proposal.pdf`), pandas documentation [7] | Written for this project |
| `src/lakegeneva/common/open_meteo.py` | Open-Meteo Forecast API documentation, "JSON Return Object" (`hourly_units`, `utc_offset_seconds`) [3]; MS3 editorial point A3 | Written for this project |
| `src/lakegeneva/common/raw_files.py` | A review of this repository found that a second download on the same day replaced the first file | Written for this project |
| `src/lakegeneva/common/web.py`, `tests/fixtures/replay/` | MS2 review point A3: run the image in CI on saved API answers | Written for this project; one saved answer per API, chosen by host and path, so the dates of the requests do not matter |
| `src/lakegeneva/common/location.py` | A review of this repository found the coordinates repeated in three scripts; the second point on the lake for MS2 review point B2, with the grid cell over the water (Open-Meteo `cell_selection` [16]) | Written for this project |
| `src/lakegeneva/features/build_features.py` | pandas documentation [7] (Parquet) | Written for this project |
| `src/lakegeneva/features/check_fresh.py` | A review of this repository found that a source sending old data would keep the job green; MS2 review point A2: check the row of the issue day D instead of an age in days | Written for this project; GitHub's `::warning::` line for a delayed day (GitHub Actions workflow commands [17]) |
| `src/lakegeneva/features/tag_data.py` | MS2 review point A1 (also Reviewer A): name each data version after its issue day and tag it `data-YYYY-MM-DD` | Written for this project; a tag never moves, so a model that logged it always finds its table |
| `src/lakegeneva/features/run_pipeline.py` | The steps of the daily job (`feature-pipeline.yml`); "no shell tricks" from the Block 3 exercise [12] | Written for this project |
| `.dvc/config`, `data/raw.dvc`, `data/features.dvc` | Block 1 exercise, Part A (version the data with DVC) [5] | Google Cloud Storage instead of the local S3 bucket; the key path only in `.dvc/config.local` (not in Git) |
| `src/lakegeneva/common/settings.py` | MS3 editorial point E2: one file for the windows, thresholds and gate limits | Written for this project; the numbers and their reasons were moved here from `baselines.py`, `train.py` and `gate.py` |
| `src/lakegeneva/common/baselines.py` | Trend-adjusted persistence and bootstrap interval suggested in the MS1 reviews (A1, A2/B2); its factor fitted and frozen on the validation days as asked in the MS2 reviews (B1); moving-block bootstrap [8] | Written for this project |
| `src/lakegeneva/common/feature_store.py` | MS2 review point E1 (also A1): one read function for the feature table that names its data version; `dvc get --rev` from the DVC command reference [15] | Written for this project; the check of the data version moved here from `track.py` |
| `src/lakegeneva/common/forecasting.py` | A review of this repository found that "last reading + change" existed only inside the walk-forward test, so the live forecast would have had to repeat it by hand (training-serving skew) | Written for this project |
| `src/lakegeneva/training/train.py` | Ridge regression and scaling from the scikit-learn documentation [13]; walk-forward test as planned in the MS2 summary (review points A1, B2) | Written for this project |
| `src/lakegeneva/training/experiments.py` | SW09 lecture, "Your pipeline": baseline ladder, how much data, how often to retrain [14]; MS2 review point B2: forecast run and weather point | Own experiments on this project's data; the lecture's scripts are not used |
| `src/lakegeneva/training/track.py` | Block 1 exercise solution, `train.py`: log the parameters, the git commit, the metrics and the model; register it; alias `champion` [5] | The DVC data version is logged too; the evaluation tables are saved with each run; the signature names the output (a change); the gate (`gate.py`) decides about the alias, and a person can promote by hand |
| `src/lakegeneva/training/gate.py` | Review point B3 (15.11.2026) and a second review of the design (17.11.2026): no decision from the test days, fail-closed | Written for this project |
| `src/lakegeneva/app/page.py`, `.streamlit/config.toml` | Streamlit [19] and Vega-Altair [20] documentation | Written for this project; shows only what the pipelines published, and says openly when a forecast is old, missing or not judged yet |
| `src/lakegeneva/app/reader.py` | The file layouts of `inference/predict.py` and `monitoring/served.py` | Written for this project; loads no MLflow and no scikit-learn, and a test keeps the layouts equal to the pipelines |
| `Dockerfile.app` | Block 1 exercise, Part C (multi-stage image, non-root, HEALTHCHECK with Python) [5] | Streamlit instead of FastAPI, only the dependency group `app`, port 8080 for Google Cloud Run, base images pinned by digest |
| `deploy/page.sh` | Google Cloud documentation of Cloud Run (`gcloud run deploy`, public access, WebSockets, prices) and Artifact Registry [21]; `crane` uploads the image [22] | Written for this project; an identity that may only read the bucket, at most one machine, and the image is named after the Git commit |
| `DATACARD.md` | Block 1 lecture: document column names, dtypes and missing-value handling in a DATACARD.md [4] | Written for this project |

**AI use:** Anthropic Claude helped me write and test the code and the documentation. 

## References
[1] FOEN/BAFU (2026). BAFU Data Platform, Hydrological Observations API (GraphQL). accessed on 11.10.2026 from data.bafu.admin.ch
[2] Existenz.ch (2026). Hydrology API (republished BAFU data). accessed on 01.10.2026 from api.existenz.ch
[3] Open-Meteo (2026). Weather Forecast API. accessed on 20.10.2026 from open-meteo.com/en/docs
[4] Bär, Florian (2026). Versioning and Containerization, MLOps HS26 Block 1, lecture slides. Lucerne University of Applied Sciences and Arts.
[5] Bär, Florian (2026). Course project, Block 1: version the data, track the model, ship the service (exercise_quotes_1_version_and_ship), Part A: DVC, Part C: Docker, Part D: CI. MLOps HS26, Lucerne University of Applied Sciences and Arts.
[6] Open-Meteo (2026). Previous Runs API. accessed on 27.10.2026 from open-meteo.com/en/docs/previous-runs-api
[7] pandas development team (2026). pandas documentation, version 3.1. accessed on 27.10.2026 from pandas.pydata.org/docs
[8] Künsch, Hans R. (1989). The Jackknife and the Bootstrap for General Stationary Observations. The Annals of Statistics 17(3), 1217-1241.
[9] Open-Meteo (2026). Single Runs API. accessed on 27.10.2026 from open-meteo.com/en/docs/single-runs-api
[10] KTH (2026). ID2223 project showcase 2025/26: Water Temperature at Södertälje. accessed on 27.10.2026 from id2223kth.github.io/assignments/2026/ID2223Projects2026.html
[11] Eawag (2026). Alplakes, lake simulations and forecasts. accessed on 27.10.2026 from alplakes.eawag.ch
[12] Bär, Florian (2026). Course project, Block 3: scrape the data (exercise_quotes_3_scrape), Dockerfile. MLOps HS26, Lucerne University of Applied Sciences and Arts.
[13] scikit-learn developers (2026). scikit-learn documentation, version 1.9: Ridge, StandardScaler, Pipeline. accessed on 14.11.2026 from scikit-learn.org/stable
[14] Bravin, Marc (2026). Efficiency Techniques, MLOps HS26 SW09, lecture slides. Lucerne University of Applied Sciences and Arts.
[15] DVC (2026). Command reference: dvc get, version 3.67.1 (`dvc get --help`). checked on 24.11.2026
[16] Open-Meteo (2026). Weather Forecast API, parameter `cell_selection` (land, sea, nearest). accessed on 26.11.2026 from open-meteo.com/en/docs
[17] GitHub (2026). Workflow commands for GitHub Actions: `::warning title=...::message`. accessed on 26.11.2026 from docs.github.com/en/actions/reference/workflows-and-actions/workflow-commands
[18] Astral (2026). Ruff, version 0.17.6: rules E, F, UP, B and ANN (`ruff check --show-settings`, docs.astral.sh/ruff/rules). checked on 27.11.2026
[19] Streamlit (2026). Streamlit, version 1.69.0: documentation in the package (`st.metric`, `st.altair_chart`, `st.cache_data`, `AppTest`, `streamlit config show`). checked on 22.12.2026
[20] Vega-Altair developers (2026). Vega-Altair, version 6.4.0: documentation in the package. checked on 22.12.2026
[21] Google Cloud (2026). Cloud Run and Artifact Registry documentation and prices. accessed on 22.12.2026 from docs.cloud.google.com/run/docs, docs.cloud.google.com/artifact-registry/docs and cloud.google.com/run/pricing
[22] Google (2026). go-containerregistry, version 0.22.1: `crane push` and the checksums of the release. accessed on 22.12.2026 from github.com/google/go-containerregistry
