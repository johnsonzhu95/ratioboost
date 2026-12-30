# RatioBoost

Scale-free, explainable detection of rare events in financial-statement panels: accounting
misstatements, bankruptcies, or any other label attached to entity-period data.

Models trained on raw statement items learn thresholds in currency units. The same filing then gets a
different score once it is expressed in thousands instead of millions, and explanations read "total
assets above 812.4". RatioBoost describes statements through all pairwise ratios, their changes over
time and within-period ranks. Changing the unit leaves the ranking untouched, and every score can be
traced back to statement items.

![Overview](docs/assets/overview.png)

## What is included

- **Representation.** `RatioRepresentation` turns any panel described by a schema into level, dynamic
  and peer features. Pairs are oriented from the data; negative and zero items need no special
  treatment.
- **Estimator.** `RatioBoost` trains seeded LightGBM ensembles, combines their ranks and returns a
  shortlist for a given inspection budget. Models are saved as text files and JSON.
- **Explanations.** TreeSHAP values aggregated to items, statement sections and views without losing
  the total, plus a short review note per case.
- **Audits.** Unit changes, stability between retrainings, and faithfulness under deletion.
- **Benchmark.** Out-of-time splits with reporting gaps and case relabelling, budget metrics, paired
  bootstrap, resumable runs from YAML files. Eleven detectors take part, among them RUSBoost, AGX and
  TRACE.

## Installation

```bash
git clone <repository url>
cd ratioboost
pip install -e .                  # core
pip install -e ".[benchmarks]"    # adds XGBoost, imbalanced-learn and numba
```

Python 3.10 or newer. No GPU required.

## Quick start

```python
from ratioboost import RatioBoost, RollingOrigin, load_dataset

panel = load_dataset("aaer")  # downloaded on first use
split = next(RollingOrigin(periods=[2005], train_start=1991, gap=2).split(panel))

model = RatioBoost(n_ensembles=5).fit(panel, split.train, split.y_train)
shortlist = model.shortlist(panel, period=2005, budget=0.01)

explanation = model.explain(panel, split.test)
print(explanation.importance("group"))
print(explanation.memo(shortlist[0]))
```

`python examples/quickstart.py` does the same on simulated data within seconds. A review note looks
like this (items are Compustat mnemonics, e.g. `ppegt` for gross property, plant and equipment):

> **Firm A, fiscal year 2005**
>
> Model output -0.48 log-odds, baseline -5.79.
>
> | Relation | Value | Typical | Contribution |
> |---|---:|---:|---:|
> | rank(price) | 0.905 | 0.5 | +0.283 |
> | ppegt/lt | 0.189 | 0.869 | +0.230 |
> | ppegt/at | 0.0925 | 0.405 | +0.204 |
> | rank(size:mv) | 0.86 | 0.5 | +0.181 |
> | sstk/che | 1.12 | 0.0833 | +0.166 |
> | cogs/rect | 1.2 | 3.95 | +0.120 |
>
> Items: ppegt (+0.48), mv (+0.43), at (+0.40), sstk (+0.35), sale (+0.34).
>
> Groups: Assets (+1.80), Liabilities and equity (+1.20), Income statement (+1.16), Market (+0.77), Financing flows (+0.39).

## Your own data

Describe the columns once; everything else follows from the schema.

```python
from ratioboost import Panel, PanelSchema, size_and_growth

schema = PanelSchema(
    entity="bank_id",
    time="quarter",
    monetary=("total_assets", "loans", "provisions", "deposits", "equity", "interest_income"),
    peers=size_and_growth(size=["total_assets"], growth=["loans", "deposits"]),
    label="distress_next_year",
)
panel = Panel(frame, schema)
```

See [docs/custom-data.md](docs/custom-data.md) and
[examples/custom_panel.py](examples/custom_panel.py).

## Results

All numbers come from the configurations in `configs/` and are stored in `results/`. Metrics are means
over the test years; stochastic detectors use five seeds with averaged ranks. "@1%" refers to
inspecting the top 1% of each year.

### Accounting misstatements

146,045 firm-years of listed U.S. companies with SEC enforcement labels (Bao et al. 2020). Test years
2003-2008, training up to two years before the test year. 0.7% of the test observations are misstated.

| Detector | AUC | AP | NDCG@1% | Precision@1% | Sensitivity@1% |
|---|---:|---:|---:|---:|---:|
| RatioBoost | 0.715 | **0.0251** | **0.044** | **3.1%** | 3.5% |
| TRACE | 0.721 | 0.0202 | 0.027 | 2.5% | 2.9% |
| AGX | **0.722** | 0.0200 | 0.028 | 2.5% | 3.0% |
| XGBoost | 0.705 | 0.0179 | 0.027 | 2.5% | 3.0% |
| Logit (ratios) | 0.691 | 0.0179 | 0.029 | 2.0% | **3.7%** |
| Neural network | 0.663 | 0.0177 | 0.030 | 1.7% | 2.3% |
| LightGBM (raw+ratios) | 0.704 | 0.0176 | 0.026 | 2.5% | 2.8% |
| RUSBoost (raw) | 0.718 | 0.0175 | 0.013 | 1.7% | 1.5% |
| LightGBM (raw) | 0.713 | 0.0171 | 0.021 | 2.3% | 2.6% |
| Additive stumps | 0.673 | 0.0169 | 0.029 | 2.8% | 3.1% |
| RUSBoost (ratios) | 0.662 | 0.0168 | 0.028 | 2.0% | 2.9% |
| Random forest | 0.704 | 0.0157 | 0.009 | 1.1% | 1.0% |
| Logit (raw+ratios) | 0.681 | 0.0148 | 0.005 | 0.6% | 0.7% |

![NDCG and sensitivity by inspected share](docs/assets/budgets.png)

RatioBoost puts the most misstatements at the top of the list and has the highest NDCG at every budget
between 0.5% and 10%. AGX and TRACE have the highest AUC. The differences in AUC between the leading
detectors are within sampling error; `results/aaer/main/comparison.csv` contains the intervals.

`results/aaer/later_years` covers 2009-2014. Labels of these years are sparse and incomplete, and the
order changes: the logit on ratios has the highest AUC (0.749, RatioBoost 0.723) and AGX the highest
average precision.

### Bankruptcy

6,190 listed U.S. companies (Lombardo et al. 2022), training until 2014, test years 2016-2018. The
settings are those of the misstatement benchmark, without tuning.

| Detector | AUC | AP | NDCG@1% | Precision@1% | Sensitivity@1% |
|---|---:|---:|---:|---:|---:|
| XGBoost | 0.915 | **0.513** | **0.816** | **79.7%** | **18.2%** |
| LightGBM (raw+ratios) | **0.922** | 0.511 | 0.800 | 78.3% | 17.1% |
| RUSBoost (raw) | 0.905 | 0.511 | 0.809 | **79.7%** | **18.2%** |
| Random forest | **0.922** | 0.508 | 0.796 | **79.7%** | **18.2%** |
| LightGBM (raw) | 0.910 | 0.482 | 0.598 | 63.0% | 16.7% |
| Additive stumps | 0.901 | 0.467 | 0.748 | 75.4% | 14.8% |
| RatioBoost (with raw items) | 0.912 | 0.435 | 0.454 | 43.5% | 13.0% |
| RatioBoost | 0.898 | 0.410 | 0.661 | 60.1% | 14.5% |
| Neural network | 0.859 | 0.380 | 0.499 | 37.9% | 11.0% |
| Logit (raw+ratios) | 0.864 | 0.319 | 0.353 | 33.6% | 7.6% |
| Logit (Altman ratios) | 0.843 | 0.224 | 0.246 | 21.0% | 4.8% |

Here size itself is informative and all values share one unit, so detectors with raw items rank
better. Adding the raw items to RatioBoost, a choice made on earlier years, narrows the gap in AUC and
average precision. [docs/custom-data.md](docs/custom-data.md#scale-free-or-not) discusses when to do so.

### Changing the unit

AUC after the test statements, including the prior-year figures, are converted from millions to
thousands. The models are not retrained; every detector is audited with one seed.

| Dataset | Detector | Original | Converted | Rank correlation |
|---|---|---:|---:|---:|
| Misstatements | RatioBoost | 0.709 | 0.709 | 1.000 |
| Misstatements | AGX | 0.722 | 0.708 | 0.768 |
| Misstatements | TRACE | 0.723 | 0.670 | 0.783 |
| Misstatements | LightGBM (raw) | 0.707 | 0.557 | 0.343 |
| Bankruptcy | RatioBoost | 0.895 | 0.895 | 1.000 |
| Bankruptcy | RatioBoost (with raw items) | 0.909 | 0.891 | 0.967 |
| Bankruptcy | XGBoost | 0.913 | 0.879 | 0.851 |
| Bankruptcy | LightGBM (raw) | 0.909 | 0.764 | 0.665 |

## Command line

```bash
ratioboost list
ratioboost run configs/bankruptcy/main.yaml --out runs/bankruptcy
ratioboost compare runs/bankruptcy --reference RatioBoost
ratioboost audit rescaling configs/bankruptcy/audit.yaml --out runs/rescaling.csv
ratioboost explain configs/aaer/main.yaml --period 2005 --top 5 --out runs/notes.md
```

Runs can be interrupted and continued with the same command.

## Documentation

| | |
|---|---|
| [docs/method.md](docs/method.md) | Representation, invariance, explanations, audits |
| [docs/custom-data.md](docs/custom-data.md) | Schema reference and choice of protocol |
| [docs/detectors.md](docs/detectors.md) | Available detectors, AGX and TRACE, adding your own |
| [docs/reproducing.md](docs/reproducing.md) | Commands and run times for all results |

## Data

The datasets are not part of this repository. They are downloaded from their original sources, verified
by checksum and cached in `~/.cache/ratioboost` (or `$RATIOBOOST_DATA`). Please cite the original
publications when you use them, and check their terms.

## References

- Bao Y, Ke B, Li B, Yu YJ, Zhang J (2020) Detecting accounting fraud in publicly traded U.S. firms
  using a machine learning approach. *Journal of Accounting Research* 58(1):199-235
- Chen J, Han X, Zhang X, Yang Y (2023) Exact concept-level explanations for early detection of
  financial misstatements. *Eurasia Journal of Science and Technology* 5(2):34-48
- Chen J, Zhang X, Han X (2023) Explainable identification of tax-related financial reporting anomalies
  in U.S. public companies. *World Journal of Economics and Business Research* 1(1):33-45
- Dechow PM, Ge W, Larson CR, Sloan RG (2011) Predicting material accounting misstatements.
  *Contemporary Accounting Research* 28(1):17-82
- Ke G et al. (2017) LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS* 30
- Lombardo G, Pellegrino M, Adosoglou G, Cagnoni S, Pardalos PM, Poggi A (2022) Machine learning for
  bankruptcy prediction in the American stock market: dataset and benchmarks. *Future Internet*
  14(8):244
- Lundberg SM et al. (2020) From local explanations to global understanding with explainable AI for
  trees. *Nature Machine Intelligence* 2:56-67

## License

MIT, see [LICENSE](LICENSE). The license covers the code, not the datasets.
