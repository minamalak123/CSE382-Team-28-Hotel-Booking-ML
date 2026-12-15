import importlib
import importlib.util
from types import ModuleType

MODEL_MODULES = {
    "logistic_regression": "src.classification.models.logistic_regression",
    "decision_tree": "src.classification.models.decision_tree",
    "xgboost": "src.classification.models.xgboost_clf",
    "random_forest": "src.classification.models.random_forest",
    "knn": "src.classification.models.knn",
}
REQUIRED = ("NAME", "SEARCH_SPACE", "N_ITER", "build")


def available_models() -> list[str]:
    """Registered names whose module file exists on this branch."""
    return [name for name, path in MODEL_MODULES.items()
            if importlib.util.find_spec(path) is not None]


def get_model(name: str) -> ModuleType:
    """Import and return the model module, after checking it has the agreed interface."""
    if name not in MODEL_MODULES:
        raise ValueError(f"Unknown model '{name}'. Registered: {list(MODEL_MODULES)}")
    path = MODEL_MODULES[name]
    if importlib.util.find_spec(path) is None:
        raise ModuleNotFoundError(f"Model '{name}' is registered but {path} does not exist "
                                  f"on this branch yet. Available: {available_models()}")
    module = importlib.import_module(path)
    missing = [attr for attr in REQUIRED if not hasattr(module, attr)]
    if missing:
        raise AttributeError(f"{path} is missing {missing}")
    if module.NAME != name:
        raise ValueError(f"{path} has NAME='{module.NAME}', expected '{name}'")
    return module 