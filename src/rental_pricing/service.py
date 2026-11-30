import time

import pandas as pd
import uvicorn
from fastapi import Body, FastAPI

from rental_pricing import model_loader
from rental_pricing.base import Stage
from rental_pricing.features import FeatureBuilder
from rental_pricing.prediction_log import PredictionLogger
from rental_pricing.preprocess import Preprocessor

RAW_COLUMNS = [
    "row_id", "listing_key", "room", "pos_x", "pos_y", "guests", "host_start",
    "amenities", "bath_desc", "area_code", "rating", "property", "bedrooms", "beds",
    "reviews_total", "reviews_last_year", "first_review", "last_review", "min_nights",
    "max_nights", "avail_30", "avail_365", "host_superhost", "host_response",
    "host_listings", "instant_book", "rating_location", "rating_value", "rating_clean",
]


class PricingService(Stage):
    """Online service: answers one listing at a time with a predicted nightly price."""

    def __init__(self, model_uri=model_loader.DEFAULT_MODEL_URI, landmarks_path="data/landmarks.csv"):
        self.model, self.name, self.version, self.alias = model_loader.load(model_uri)
        self.preprocessor = Preprocessor(drop_duplicates=False)
        self.features = FeatureBuilder(landmarks_path)
        self.logger = PredictionLogger()

    def predict(self, listing: dict) -> float:
        start = time.perf_counter()
        raw = pd.DataFrame([listing]).reindex(columns=RAW_COLUMNS)
        X = self.features.build(self.preprocessor.clean(raw))
        price = float(self.model.predict(X)[0])
        latency_ms = (time.perf_counter() - start) * 1000
        self.logger.log(raw, [price], self.name, self.version, self.alias, latency_ms)
        return price

    def create_app(self) -> FastAPI:
        app = FastAPI(title="Rental pricing")

        
        @app.post("/predict")
        def predict(listing: dict = Body(...)):
            return {
                "prediction": self.predict(listing),
                "model_name": self.name,
                "model_version": self.version,
                "model_alias": self.alias,
            }

        return app

    def run(self, host="0.0.0.0", port=8000):
        uvicorn.run(self.create_app(), host=host, port=port)