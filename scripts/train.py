import argparse

from rental_pricing.train import Trainer


def main():
    parser = argparse.ArgumentParser(description="Train a model and register it in MLflow.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", choices=["ridge", "hgb"], default="hgb")
    parser.add_argument("--alias", choices=["champion", "challenger"])
    args = parser.parse_args()

    Trainer(args.model, args.alias).run(args.data)


if __name__ == "__main__":
    main()