import time
from pathlib import Path

import pandas as pd

from rental_pricing import model_loader
from rental_pricing.base import Stage
from rental_pricing.features import FeatureBuilder
from rental_pricing.prediction_log import PredictionLogger
from rental_pricing.preprocess import Preprocessor


class BatchScorer(Stage):
    """Scores a whole raw CSV: one prediction per input row, duplicates and dirty rows included."""

    def __init__(self, landmarks_path="data/landmarks.csv"):
        self.landmarks_path = landmarks_path

    def run(self, input_path, output_path, model_uri=model_loader.DEFAULT_MODEL_URI):
        start = time.perf_counter()

        raw = pd.read_csv(input_path)
        model, name, version, alias = model_loader.load(model_uri)

        clean = Preprocessor(drop_duplicates=False).clean(raw)
        features = FeatureBuilder(self.landmarks_path).build(clean)
        preds = model.predict(features)

        out = pd.DataFrame({"row_id": raw["row_id"], "prediction": preds})
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(output_path, index=False)

        latency_ms = (time.perf_counter() - start) * 1000 / len(raw)
        PredictionLogger().log(raw, preds, name, version, alias, latency_ms)

        print(f"Scored {len(raw)} rows with {model_uri} -> {output_path}")
        return out