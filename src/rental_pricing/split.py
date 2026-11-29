from pathlib import Path

import pandas as pd

from rental_pricing.base import Stage


class HoldoutSplitter(Stage):
    """Splits the new drop into train and holdout. Holdout = part of the listings that are new."""

    def __init__(self, holdout_frac=0.5, seed=42):
        self.holdout_frac = holdout_frac
        self.seed = seed

    def run(self, old_path, new_path, train_path, holdout_path):
        old = pd.read_csv(old_path)
        new = pd.read_csv(new_path)

        is_new = ~new["listing_key"].isin(old["listing_key"])
        holdout = new[is_new].sample(frac=self.holdout_frac, random_state=self.seed)
        train = new.drop(holdout.index)

        for df, path in [(train, train_path), (holdout, holdout_path)]:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index=False)

        print(f"{is_new.sum()} new listings, holdout {len(holdout)}, train {len(train)}")
        return train, holdout