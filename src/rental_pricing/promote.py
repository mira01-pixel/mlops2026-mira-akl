import mlflow
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import mean_absolute_error

from rental_pricing.base import Stage
from rental_pricing.train import MODEL_NAME, TARGET


class Promoter(Stage):
    """Moves the champion alias to the challenger only if it has a lower MAE on the holdout."""

    def __init__(self, model_name=MODEL_NAME):
        self.model_name = model_name
        self.client = MlflowClient()

    def score(self, alias, holdout):
        version = self.client.get_model_version_by_alias(self.model_name, alias).version
        model = mlflow.sklearn.load_model(f"models:/{self.model_name}@{alias}")
        preds = model.predict(holdout.drop(columns=TARGET))
        return version, mean_absolute_error(holdout[TARGET], preds)

    def run(self, holdout_path):
        holdout = pd.read_csv(holdout_path)
        champ_version, champ_mae = self.score("champion", holdout)
        chall_version, chall_mae = self.score("challenger", holdout)

        print(f"champion   v{champ_version}: MAE {champ_mae:.2f}")
        print(f"challenger v{chall_version}: MAE {chall_mae:.2f}")

        if chall_mae < champ_mae:
            self.client.set_registered_model_alias(self.model_name, "champion", chall_version)
            print(f"Promoted: champion is now v{chall_version}")
            return True
        print(f"Kept: champion stays v{champ_version}")
        return False