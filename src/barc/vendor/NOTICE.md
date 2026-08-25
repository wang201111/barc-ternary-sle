# Vendored modules

`utils_solubility.py` and `binary_predictor.py` are reproduced here byte-for-byte
from the authors' own codebase, which is also released as part of PC-CVAE
(<https://github.com/wang201111/PC-CVAE>, MIT licence). They are vendored rather
than declared as an external dependency so that this repository can be cloned and
run without a second checkout.

Only two objects from these modules are used by this project:

| Object | Used by |
|---|---|
| `utils_solubility.DNN` | `barc.dnn_trainer`, `barc.model_store` |
| `binary_predictor.BinaryPredictor` | `barc.boundary_models` |

`utils_solubility.PhysicalConsistencyEvaluator` and `PhysicsConfig` are imported
lazily by `barc.metrics.physics_scores`, which is optional and not used by any
result reported in the manuscript.
