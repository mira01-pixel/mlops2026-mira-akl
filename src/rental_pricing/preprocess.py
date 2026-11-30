from pathlib import Path

import pandas as pd

from rental_pricing.base import Stage

DATE_COLS = ["host_start", "first_review", "last_review"]
ROOM_FIXES = {"entire home": "entire home/apt"}
PROPERTY_FIXES = {"entire rental": "entire rental unit"}
TEXT_COLS = [
    "listing_key", "room", "property", "amenities", "bath_desc", "area_code",
    "host_response", "host_superhost", "instant_book", "host_start", "first_review", "last_review",
]
NUMERIC_COLS = [
    "pos_x", "pos_y", "guests", "rating", "bedrooms", "beds", "reviews_total",
    "reviews_last_year", "min_nights", "max_nights", "avail_30", "avail_365",
    "host_listings", "rating_location", "rating_value", "rating_clean",
]


class Preprocessor(Stage):
    """Cleans raw listings: spellings, impossible values, dates, duplicates."""

    def __init__(self, drop_duplicates: bool = True):
        self.drop_duplicates = drop_duplicates

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # Fix 0: number columns must contain numbers
        for col in NUMERIC_COLS:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in TEXT_COLS:
            df[col] = df[col].astype("str")

        # Fix 1: room spellings
        df["room"] = df["room"].str.strip().str.lower().replace(ROOM_FIXES)

        # Fix 2: property spellings
        df["property"] = df["property"].str.strip().str.lower().replace(PROPERTY_FIXES)

        # Fix 3: impossible values become missing
        df["guests"] = df["guests"].mask(df["guests"] <= 0)
        df["bedrooms"] = df["bedrooms"].mask(df["bedrooms"] < 0)
        df["min_nights"] = df["min_nights"].mask(df["min_nights"] >= 9999)

        # Fix 4: text dates become real dates
        for col in DATE_COLS:
            df[col] = pd.to_datetime(df[col], format="%d/%m/%Y", errors="coerce")

        # Fix 5: duplicates (training only)
        if self.drop_duplicates:
            df = df.drop_duplicates(subset="listing_key")

        return df

    def run(self, input_path, output_path):
        df = pd.read_csv(input_path)
        df = self.clean(df)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        return df