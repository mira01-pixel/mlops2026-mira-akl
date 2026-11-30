import mlflow
from mlflow import MlflowClient

from rental_pricing.train import MODEL_NAME

DEFAULT_MODEL_URI = f"models:/{MODEL_NAME}@champion"


def load(model_uri):
    """Loads a model and returns (model, name, version, alias)."""
    model = mlflow.sklearn.load_model(model_uri)
    if model_uri.startswith("models:/") and "@" in model_uri:
        name, alias = model_uri.removeprefix("models:/").split("@")
        version = str(MlflowClient().get_model_version_by_alias(name, alias).version)
        return model, name, version, alias
    return model, MODEL_NAME, None, None