# Weather and daily bike rental demand

DSA101 · Team Bike Demand · Gebze Technical University

How much does same-day observed weather add to calendar information when predicting daily Capital Bikeshare rentals on later dates?

## Reproduce the paper

Use **64-bit Python 3.14** and a clean virtual environment. The reference run used Python 3.14.7 on Windows x86-64. Download the repository with **Code → Download ZIP**, extract it, then open a terminal in the folder containing `analysis.py`.

```bash
python -m venv .venv
```

On Windows PowerShell, run the following two commands.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe analysis.py
```

On macOS or Linux use the following commands.

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python analysis.py
```

Once dependencies are installed, the analysis works offline. It reads the included daily records, refits every pipeline from scratch and writes all results to `results/`. Re-running overwrites generated files. The script needs no notebook state or API keys.

## Where to check each result

| File in results | Contents |
|---|---|
| summary.csv | Counts, mean, SD, median, range, event coverage and weather groups |
| weather.csv | All four quarterly evaluations, MAE and RMSE, paired changes and 95% intervals |
| paired_checks.csv | Block-length sensitivity, method ablation and joint baseline-to-final comparison |
| exploratory.csv | Q3 feature removals and festival comparisons |
| predictions.csv | All daily predictions for 2012, with outcomes and quarter identifiers |
| fig1_effects, fig2_daily, fig3_quarters | All paper figures in PNG and vector PDF |

C denotes calendar only. W denotes calendar **plus** observed weather. LR is linear regression and GB is gradient boosting. Gains are baseline error minus candidate error. For the feature-removal rows the reduced model is the baseline, so a positive value means removing that input hurt performance. Relative gains use the baseline as denominator. Intervals are paired moving-block bootstrap percentiles with 10,000 draws and seed 2026.

The test uses October through December 2012 after a 639-day refit. With the pinned packages the expected test MAEs in rentals/day are 1,277.85 (LR-C), 990.50 (LR-W), 2,172.07 (GB-C) and 971.96 (GB-W). The paper reports this clean rerun. Some boosted-tree scores differ from the earlier presentation notebook, which did not pin its library versions. Keep the package versions fixed when comparing results. All point estimates and figures are computed from the data. The output uses full precision for comparisons before rounding.

Weather was measured on the target day. These are retrospective conditional predictions. An operational day-ahead study would need forecasts available at the time of the decision.

## Data and attribution

H. Fanaee-T (2013), [Bike Sharing](https://doi.org/10.24432/C5W894), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The included `day.csv` is the daily file from the [original archive](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip), with unchanged values. Line endings may differ after checkout. The script creates elapsed days and event flags in memory and excludes both target components.

The exploratory event windows follow the team's original calendar coding, including both endpoints. Sources include the [2011 National Mall guide](https://npshistory.com/publications/nama/newspaper/apr-2011.pdf), [Library of Congress in 2012](https://blogs.loc.gov/loc/2012/03/pretty-in-pink/) and Smithsonian Folklife programs for [2011](https://festival.si.edu/past-program/2011) and [2012](https://festival.si.edu/past-program/2012). These flags mark calendar periods only. They are excluded from the final test models.

ChatGPT assisted with code preparation, statistical checks and documentation.
