import os

import numpy as np
import pytest

from ratioboost import RollingOrigin, load_dataset
from ratioboost.datasets import synthetic


@pytest.fixture(scope="session")
def panel():
    return synthetic.load(n_firms=300, n_quarters=14, seed=3)


@pytest.fixture(scope="session")
def split(panel):
    return next(RollingOrigin([12], train_start=1, gap=2).split(panel))


@pytest.fixture(scope="session")
def aaer():
    """Real misstatement panel; only used if it has been downloaded or downloads are allowed."""
    if not os.environ.get("RATIOBOOST_DATA"):
        pytest.skip("set RATIOBOOST_DATA to run tests on the public datasets")
    return load_dataset("aaer")


@pytest.fixture
def rng():
    return np.random.default_rng(0)
