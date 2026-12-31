# How much history should a conformal predictor keep?

This package includes two proposed extensions to weighted split conformal regression, the paper comparison, a controlled stress test, two real prediction tasks and an offline demonstration. All commands below run from this software directory after extracting the ZIP.

## Run the live example

Open [demo.html](demo.html) directly in a browser. The file is self-contained and runs without Python or a web server. It contains 242 forecasts from the first matched simulation path. Each interval uses only previous labels. The next response stays hidden until revealed.

| Key or control | What it shows |
| --- | --- |
| **1** | Step 501, the first unseen coefficient jump |
| **2** | Step 571, recovery on the same path |
| **3** | Step 1,541, when predictor four returns to its normal scale |
| **Space** | Reveal or hide the next response |
| **5%, 10%, 20%** | Recompute the display using the saved predictions for each information floor |
| **← / →**, slider or **Play** | Explore the selected window |
| **F** | Toggle full screen in browsers that support it |

Press **3**, ask which interval will contain the response, then press **Space**. At the 10% floor the guarded interval covers −0.543. At 5% the same observation falls just above the interval. This selected example illustrates the calculation. The coverage estimates in the report use all paths.

## Reproduce the results

Use Python 3.10 or newer and NumPy. The data are included. After installing the requirement no network connection is needed. Run this small check first.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python run.py --trials 2 --workers 2 --out smoke
python sensitivity.py --trials 2 --out smoke
python check_results.py smoke
```

The small run reproduces the first two simulation paths per setting and both real datasets. For the full report run the following commands.

```sh
python run.py --workers 5 --out rerun
python sensitivity.py --out rerun
python check_results.py rerun
python diagnostics.py rerun
python demo.py --out demo_rebuilt.html
```

The reference run used Python 3.12.1 and NumPy 2.5.5. The main simulation took about 7.3 minutes with five workers on the test machine. Use fewer workers on a smaller computer. The default output of the two experiment commands is `results`, so the examples use `--out` to preserve the included results. Roundoff may differ slightly across linear algebra implementations. Rebuilds compared against the reference require the same seed and at most 200 paths. For exploratory runs with a different seed, inspect the output with `diagnostics.py` instead.

## Experimental design

- `run.py` generates five settings with 200 paths each. Every path has 2,000 rows and 1,900 one-step forecasts. All methods share each path. The stable, jump and drift designs follow Appendix F. An extra noise test changes only the noise level. The weak-feature design multiplies predictor four by 0.01 during the first 40 steps of each jump before generating the response. It shares the jump design’s features and noise. Separate tasks use ordered and shuffled electricity and chronological daily rentals.
- `conformal.py` fits on earlier odd rows and calibrates on earlier even rows. `forecast(X, y)` returns zero-based times, lower and upper endpoints by method, and diagnostics. These include the zero-based cut, rolling F statistic, minimum information fraction and guarded retention multiplier. Use `forecast(X, y, sensitivity=(5., 12.), floors=(.05, .20), fixed=True)` for all 12 methods. The exported time indices are one-based.
- `sensitivity.py` uses a separate implementation with direct SVD fits on the raw training windows and independently sorts the calibration errors. It measures the first return at times 541 and 1,541 for six feature scales. Only windows intersecting a changed block need refitting across scales. It shares simulated draws, constants and the CSV writer with `run.py`.
- `test_conformal.py` and `test_guarded.py` check the corrected quantile, ties, mass, detector, matrix bound, solver fallback, independence from future labels, and agreement with separate weighted least squares. `check_results.py` verifies saved means, event windows, paired intervals, and the two shared endpoints of the scale sweep. It also checks rerun path summaries against the included reference. `diagnostics.py` prints additional event, alarm and tail summaries.

### Methods

| CSV name | Fitting | Calibration |
| --- | --- | --- |
| split | Ordinary LS | Equal weights |
| weighted_ls | Ordinary LS | Geometric weights |
| base | Geometric WLS | Geometric weights |
| fit_only | Restart WLS | Geometric weights |
| cal_only | Geometric WLS | Restart calibration |
| joint | Restart WLS | Restart calibration |
| joint_5, joint_12 | Joint rule with the indicated detector threshold | Same boundary as fitting |
| guarded | Adaptive retention with a 10% information floor | Same multiplier on earlier rows |
| guarded_0.05, guarded_0.2 | Adaptive retention at 5% or 20% | Same multiplier on earlier rows |
| fixed | Retain 10% of each older weight after a cut | Retain the same 10% |

The first three correspond to SplitCP+LS, NexSplitCP+LS and NexSplitCP+WLS in the paper. All weight exponents count steps in the original series. For each prefix, one-based odd rows fit the regression and even rows calibrate. Only the bicycle model includes an intercept. The row assignment follows the split stated in Appendix F. The authors' supplemental notebook instead starts the zero-based ranges at 1 and 2 and omits some observations. Table 2 of the report compares the actual runs against all nine published cells.

At each test time the detector can see only previous fitting pairs. It compares the last 12 such pairs to their 52 predecessors. The retained split starts at the first of the 12 recent pairs when F exceeds 8 and is a new peak in the current run. Ties keep the earlier peak. This rule never consults the true change times. Known change times enter only data generation and evaluation. The batched implementation uses prefix cross-products and zero-mass padding for shorter histories. With other parameters the correct cutoff can be infinite. The benchmark runner stops if an interval is unbounded.

### Why the guard works

Let G be the complete weighted training Gram matrix and H the part retained after the cut. Whitening with the Cholesky factor of G gives the minimum retained fraction r as the smallest generalized eigenvalue. The method uses the minimum multiplier γ that makes H + γ(G − H) at least κG in every quadratic form. When r ≥ κ the multiplier is zero. Otherwise γ = (κ − r)/(1 − r). A failed Cholesky factorization of G triggers the full-history fallback at a positive floor. The rank and solver tests explicitly cover this branch. At the primary κ = 0.10 this controls the leverage ratio by a factor of ten for positive definite G. Conditioning on past fitting pairs fixes the multiplier and cut. Coverage still depends on the conditional exchangeability or swap-distance assumptions in the report.

## Result files

| File | Contents |
| --- | --- |
| results/settings.txt | Versions, seeds, experiment sizes and primary parameters |
| results/summary.csv | Time and path means of coverage, width and interval score |
| results/table4.csv | All nine published simulation comparisons and differences |
| results/by_path.csv | Separate path means before aggregation |
| results/paired.csv | Method minus base with approximate 95% Monte Carlo intervals across paths |
| results/series.csv | Mean at every test time, or one realization for each real-data order |
| results/alarms.csv | Alarm runs, delays, protected steps, mean retention and singular-design fallbacks |
| results/contrast.csv | Guarded minus hard or fixed, paired across paths |
| results/sensitivity.csv | Coverage, hits, width and score at the two returns. Bounds are for the coverage difference against hard restart |

Coverage is a fraction. Multiply the difference between two coverages by 100 for percentage points. Width and interval score use the units of the response. Periods such as 1-20 pool the indicated steps following the two changes. Delay counts predictions made before the boundary first advances in the next 100 steps. It measures a boundary update, not the accuracy of the estimated changepoint. Paired standard errors treat each whole simulation path as an independent unit. Each real-data order is one path, without these error bars. The two returns on any path are averaged before calculating the standard error. The six scales reuse the same 200 paths.

The optional PDF builder uses the included reference results and fixed explanatory text for that experiment. On Windows with Georgia and Calibri installed, install ReportLab 5.0.0 and run `python report.py rebuilt.pdf`. Keep the reference settings for this step. The narrative describes those settings and is not a general report generator for changed experiments.

## Data and sources

The included `electricity.csv` is the 3,444-row subset of [OpenML electricity 151](https://www.openml.org/d/151), file 2419. See the [dataset description and attribution](https://datahub.io/core/openml-datasets/data/electricity). The underlying data are from M. Harries (1999), normalized by A. Bifet. Columns are nswprice, nswdemand, vicprice, vicdemand, transfer. The final column is the response. The classification label is unused.

For an optional rebuild, save [the OpenML ARFF](https://api.openml.org/data/v1/download/2419/electricity-normalized.arff) and run `python prepare_electricity.py PATH_TO_FILE`. This replaces the subset with the first 17,760 rows removed and time slots 18 through 23 retained on each remaining day, counting slots from zero. The filter follows the [authors' electricity notebook](https://rinafb.github.io/code/nonexchangeable_conformal.zip). Their Section 5.2 uses full conformal. This project's real-data comparison uses split conformal.

The included `bikes.csv` derives from H. Fanaee-T (2013), [Bike Sharing, UCI Machine Learning Repository](https://doi.org/10.24432/C5W894), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We retained the date, normalized temperature, humidity, wind speed and total count from all 731 rows of day.csv. The last column is the response. This is a same-day estimate conditional on observed weather. For an optional rebuild, download the [UCI source archive](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip) and run `python prepare_bikes.py PATH_TO_ZIP`.

The reference algorithm is from [Barber, Candès, Ramdas and Tibshirani (2023)](https://arxiv.org/abs/2202.13415v5), equations 10–11, Theorem 2 and Appendix F. The comparator for two regression windows follows [Chow (1960)](https://doi.org/10.2307/1910133). The interval score follows [Gneiting and Raftery (2007)](https://doi.org/10.1198/016214506000001437), equation 43.
