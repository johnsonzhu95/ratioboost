# Detectors

All detectors share one interface and receive the same splits, labels, seeds and metrics.

| Name in configs | Inputs | Notes |
|---|---|---|
| `ratioboost` | level, dynamic and peer views | `views`, `anchor`, `include_raw`, any LightGBM parameter |
| `lightgbm` | `raw`, `ratios` or `raw+ratios` | same learner and settings as `ratioboost` |
| `xgboost`, `random_forest` | same | |
| `rusboost` | same | 300 trees with random undersampling, as in Bao et al. (2020) |
| `additive_stumps` | same | additive model of boosted depth-one trees |
| `neural_network` | same | two hidden layers, replicated events |
| `logit`, `balanced_logit` | same | winsorised inputs; quantile-normal inputs with class weights |
| `agx` | Compustat items | concept-partitioned, monotone boosting |
| `trace` | Compustat items | cross-fitted tax residuals, dollar and rank views |

## AGX and TRACE

Both are written from the published descriptions and need the Compustat item names of the `aaer`
dataset. Settings that the papers leave open are listed in the module docstrings; the only one that
had to be chosen, the dispersion floor of TRACE, was set on the years 1999-2001. Average results of
single models on the test years 2003-2008 agree with the published ones:

| | AUC | published | AP | published |
|---|---|---|---|---|
| AGX | 0.722 | 0.723 | 0.020 | 0.019 |
| TRACE | 0.717 | 0.716 | 0.0205 | 0.0205 |

The published AUC of AGX refers to the label rule of Bao et al., which this benchmark uses; its
published average precision was reported under a slightly stricter rule.

`detectors/agx.py` provides exact concept attributions. `detectors/propagation.py` explains TRACE
scores at the level of 33 line items: exact single-baseline TreeSHAP, an Owen-value split of each
residual, and propagation through the expectation models. The attributions add up to the score
difference between a firm and its peers.

## Adding a detector

```python
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

from ratioboost import Benchmark, Detector, register


class LinearSVM(Detector):
    def build_inputs(self, panel, seed=0, refit=True):
        return np.nan_to_num(panel.matrix(panel.schema.ratios))

    def fit(self, X, y, seed=0):
        scale = QuantileTransformer(output_distribution="normal", random_state=seed)
        return make_pipeline(scale, SGDClassifier(random_state=seed)).fit(X, y)

    def score(self, model, X):
        return model.decision_function(X)


register("linear_svm", LinearSVM)
Benchmark.from_config("my_config.yaml").run("runs/my_run")
```

`build_inputs` must not touch labels: it is computed once and reused for every split. Set
`stochastic = False` if the seed has no effect, and `seeded_inputs = True` if the inputs themselves
depend on it. Implement `global_importance` to take part in the stability audit.
