import json
import os
from datetime import UTC, datetime

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
)

DEFAULT_DB_URL = "postgresql+psycopg://mlflow:mlflow@localhost:5432/monitoring"

metadata = MetaData()
predictions_table = Table(
    "predictions", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("logged_at", DateTime(timezone=True)),
    Column("inputs", Text),
    Column("prediction", Float),
    Column("model_name", String),
    Column("model_version", String),
    Column("model_alias", String),
    Column("latency_ms", Float),
)


class PredictionLogger:
    """Adds one row per prediction to the predictions table of the monitoring database."""

    def __init__(self, db_url=None):
        db_url = db_url or os.environ.get("MONITORING_DB_URL", DEFAULT_DB_URL)
        self.engine = create_engine(db_url)
        metadata.create_all(self.engine)

    def log(self, inputs, predictions, model_name, model_version, model_alias, latency_ms):
        now = datetime.now(UTC)
        records = json.loads(inputs.to_json(orient="records"))
        rows = [
            {
                "logged_at": now,
                "inputs": json.dumps(record),
                "prediction": float(pred),
                "model_name": model_name,
                "model_version": model_version,
                "model_alias": model_alias,
                "latency_ms": float(latency_ms),
            }
            for record, pred in zip(records, predictions, strict=True)
        ]
        with self.engine.begin() as conn:
            conn.execute(predictions_table.insert(), rows)