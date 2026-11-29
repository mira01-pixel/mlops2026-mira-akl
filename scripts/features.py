import argparse

from rental_pricing.features import FeatureBuilder


def main():
    parser = argparse.ArgumentParser(description="Build model features.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--landmarks", default="data/landmarks.csv")
    args = parser.parse_args()

    FeatureBuilder(args.landmarks).run(args.input, args.output)


if __name__ == "__main__":
    main()