from pathlib import Path

import numpy as np
import pandas as pd

from rental_pricing.base import Stage

AMENITIES = [
    "Baking sheet", "Bed linens", "Cleaning products", "Coffee maker",
    "Cooking basics", "Dedicated workspace", "Dining table", "Dishes and silverware",
    "Dishwasher", "Essentials", "Freezer", "Hair dryer", "Hangers", "Heating",
    "Hot water", "Hot water kettle", "Iron", "Kitchen", "Microwave", "Oven",
    "Refrigerator", "Self check-in", "Shampoo", "Shower gel", "Smoke alarm",
    "TV", "Toaster", "Washer", "Wifi", "Wine glasses",
]
DATE_COLS = ["host_start", "first_review", "last_review"]


class FeatureBuilder(Stage):
    """Builds model inputs from clean listings. Learns nothing from the data."""

    def __init__(self, landmarks_path="data/landmarks.csv"):
        self.landmarks = pd.read_csv(landmarks_path)

    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Feature 1: bathrooms
        bath = df["bath_desc"].str.lower()
        df["baths"] = bath.str.extract(r"(\d+\.?\d*)")[0].astype(float)
        df.loc[bath.str.contains("half", na=False), "baths"] = 0.5
        df["bath_shared"] = bath.str.contains("shared", na=False).astype(int)

        # Feature 2: distance to each landmark, in km
        for _, lm in self.landmarks.iterrows():
            dx = df["pos_x"] - lm["pos_x"]
            dy = df["pos_y"] - lm["pos_y"]
            df[f"dist_{lm['name']}"] = np.sqrt(dx**2 + dy**2) / 1000

        # Feature 3: amenities (fixed list, so columns never change)
        amen = df["amenities"].fillna("").str.split("|")
        amen = amen.apply(lambda items: {a.strip() for a in items if a.strip()})
        df["n_amenities"] = amen.apply(len)
        for name in AMENITIES:
            col = "amen_" + name.lower().replace(" ", "_")
            df[col] = amen.apply(lambda items, name=name: int(name in items))

        # Feature 4: reviews
        for col in DATE_COLS:
            df[col] = pd.to_datetime(df[col], errors="coerce")
        df["has_reviews"] = df["first_review"].notna().astype(int)
        df["review_span_days"] = (df["last_review"] - df["first_review"]).dt.days
        gap = (df["first_review"] - df["host_start"]).dt.days
        df["host_to_first_review_days"] = gap.clip(lower=0)

        # Feature 5: t/f columns
        for col in ["host_superhost", "instant_book"]:
            df[col] = df[col].map({"t": 1, "f": 0})

        return df

    def run(self, input_path, output_path):
        df = pd.read_csv(input_path)
        df = self.build(df)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        return df