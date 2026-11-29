import argparse

from rental_pricing.preprocess import Preprocessor


def main():
    parser = argparse.ArgumentParser(description="Clean raw listings.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    Preprocessor().run(args.input, args.output)


if __name__ == "__main__":
    main()