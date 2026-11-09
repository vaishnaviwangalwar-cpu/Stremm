"""M0 demo: serve a static model with versioned responses, then swap it by hand.

Run:  python examples/serve_static.py
Then: curl -X POST localhost:8000/predict -H 'content-type: application/json' \
           -d '{"x": [0.5, 0.2, -0.1]}'
"""

import numpy as np
import uvicorn
from sklearn.linear_model import LogisticRegression

from stremm import (
    BoundedAdapter,
    Config,
    IdentityEncoder,
    Registry,
    ServedModel,
    ServingPointer,
    validate_contract,
)
from stremm.api import create_app
from stremm.wrappers import SklearnBatchAdapter

cfg = Config()
rng = np.random.default_rng(cfg.seed)
X = rng.normal(size=(500, 3))
y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
data = [(X[i].tolist(), int(y[i])) for i in range(len(X))]

model = SklearnBatchAdapter(LogisticRegression(max_iter=200))
model.fit(data)
model = BoundedAdapter(model, cfg.loss_bound)
validate_contract(model, *data[0], train_batch=data)

registry = Registry("registry.db", config_hash=cfg.hash(), seed=cfg.seed)
registry.record("run_started", cfg.to_dict())
registry.record("model_registered", {"note": "static champion"}, champion_version="v1")

pointer = ServingPointer(ServedModel("v1", model, IdentityEncoder()))

if __name__ == "__main__":
    uvicorn.run(create_app(pointer, registry), host="127.0.0.1", port=8000)
