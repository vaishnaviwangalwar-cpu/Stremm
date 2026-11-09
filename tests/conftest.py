import numpy as np
import pytest
from river import tree
from sklearn.linear_model import LogisticRegression

from stremm.wrappers import RiverAdapter, SklearnBatchAdapter


def make_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    return [(X[i].tolist(), int(y[i])) for i in range(n)]


@pytest.fixture
def data():
    return make_data()


@pytest.fixture
def sklearn_adapter(data):
    a = SklearnBatchAdapter(LogisticRegression(max_iter=200))
    a.fit(data)
    return a


@pytest.fixture
def river_adapter(data):
    a = RiverAdapter(tree.HoeffdingTreeClassifier())
    a.update(data)
    return a


@pytest.fixture(params=["sklearn", "river"])
def ready_adapter(request, sklearn_adapter, river_adapter):
    return sklearn_adapter if request.param == "sklearn" else river_adapter
