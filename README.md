# A-DHHFTS

This repository provides the core implementation of the Adaptive Double Hierarchy Hesitant Fuzzy Time Series (A-DHHFTS) model described in Section 3 of the paper. The framework integrates mixed-frequency semantic representation, rule utility-driven channel selection, dual confidence gating, and Q-learning-enhanced multi-objective optimization.

## Method guide

| Paper | Module | Computation |
| --- | --- | --- |
| §3.1, Eqs. (7)–(10) | [representation](adhhfts/representation.py) | Beta-MIDAS aggregation, causal scaling, linguistic states and admissible modifiers |
| §3.2, Eqs. (11)–(15) | [psru](adhhfts/psru.py) | Forward rule evaluation, Pareto screening and ordered pair selection |
| §3.3, Eqs. (16)–(19) | [inference](adhhfts/inference.py) | Unique antecedents, empirical consequent distributions and distance-kernel aggregation |
| §3.4, Eqs. (20)–(23) | [gating](adhhfts/gating.py) | Distance and entropy confidence, shrinkage and direct price reconstruction |
| §3.5, Eqs. (24)–(26), Algorithm 1 | [optimization](adhhfts/optimization.py) | Q-learning, multi-objective search and the normalized ideal-point compromise |

## Using the package

Run Python from the repository root. The package requires only NumPy and SciPy. It was tested with Python 3.13.5, NumPy 2.1.3 and SciPy 1.15.3.

```sh
python -m pip install numpy scipy
```

### Inputs for one forecast horizon

All time indices are zero-based positions on the same ordered axis. Let `T` be the number of sessions, `m` the antecedent order, and `L` the number of eligible releases in a low-frequency window.

| Input | Shape | Meaning |
| --- | --- | --- |
| `Panel.base` | `(T,)` | Positive observed price at each origin |
| `Panel.relative` | `(T, m)` | One-step relative changes known at each origin, oldest first, ending at that origin |
| `Panel.channels` | Ordered mapping | Unique names mapped to `Channel(values, frequency)` objects |
| Daily channel | `(T,)` | Directionally aligned signal with frequency `"daily"` |
| Monthly or weekly channel | `(T, L)` | Eligible releases, **newest first**, with frequency `"monthly"` or `"weekly"` |
| `Panel.price_scale` | `(T,)`, optional | As-of mean absolute one-step change for each origin |
| `Labels(origins, ready, actual)` | Three vectors of equal length | Increasing unique origins, earliest indices at which their outcomes are known, and positive horizon-specific target prices |

Supply relative changes as fractions. Use `NaN` for missing inputs and incomplete windows. A row must contain only information available at that origin. When earlier observations can be revised, supply both the point-in-time windows and their as-of price scales. For unrevised series, omitting `price_scale` computes the expanding scale from the last column of `relative`.

The channel mapping fixes the order within each candidate pair. The first channel receives weight `z1` and the second receives its complement. Channels of the same low frequency share beta shapes. The lag matrix stays unweighted until the model evaluates a given candidate.

### Calling the model

The fragments below show the API with caller-supplied arrays and settings. Use the paper's Section 4.2 for the structural settings, screening parameters and search bounds. `K` and `q` are the maximum linguistic indices. The number of unique neighboring rule groups is `neighbors`. The order and lag lengths follow from the array widths.

```python
import adhhfts as model

panel = model.Panel(base, relative, channels, price_scale=asof_scale)
labels = model.Labels(origins, ready, actual)
```

**Channel selection.** In each forward fold, PSRU fits rules using only outcomes known before the fold begins and scores only outcomes available by its end. Screening and final forecasting use the same inference procedure.

```python
fixed = model.Parameters(z1, lambda_D, lambda_E, g_min,
                         monthly=monthly_shapes, weekly=weekly_shapes)
selection = model.screen(
    panel, labels, train_end, fixed, K=K, q=q, neighbors=neighbors,
    n_folds=fold_count, initial_fraction=warm_up_fraction,
)
pair = selection.pair
```

`selection.candidates` contains the scores for all pairs.

**Continuous optimization.** The active coordinates are `z1`, any required monthly and weekly shape pairs in that order, then `lambda_D`, `lambda_E` and `g_min`. Each shape pair is ordered as `(a, b)`. The validation objective uses origins after the fitting cutoff whose outcomes are available by `validation_end`.

```python
names = model.parameter_names(panel, pair)
bounds = [limits[name] for name in names]
evaluate = model.validation_objective(
    panel, labels, pair, train_end, validation_end, K=K, q=q,
    neighbors=neighbors, units_per_price=units_per_price,
)
solution = model.optimize(evaluate, bounds, settings, rng)
params = model.decode(panel, pair, solution.position)
```

`limits` maps each active parameter to its lower and upper bounds. Pass a `model.SearchSettings` instance as `settings` and a NumPy `Generator` as `rng`. Section 3.5 and Table 3 of the paper describe the optimization settings.

QLE-MOAPO jointly minimizes validation MAPE and RMSE. It selects the final parameter vector from the Pareto front of all evaluated candidates using the normalized ideal-point criterion.

**Direct forecasting.** With a selected pair and its parameters, call `forecast` directly. The model refits the rule base using complete antecedents and labels with `ready <= fit_end`. It keeps the fitted scales and rules fixed for all query origins. Supply integer indices strictly after `fit_end` in `query_origins`. Forecasting requires no target values for these origins.

```python
result = model.forecast(
    panel, labels, pair, params, fit_end, query_origins,
    K=K, q=q, neighbors=neighbors,
)
```

`result.price` returns forecasts in the order of `query_origins` and in the same units as `base`. Additional outputs include gating coefficients, raw forecast changes, neighborhood distances, normalized entropy and fallback indicators.

## Data availability

All data used in this study are obtained from publicly accessible sources, as described in Section 4.1 of the paper.
