import argparse

from rental_pricing.split import HoldoutSplitter


def main():
    parser = argparse.ArgumentParser(description="Split a new drop into train and holdout.")
    parser.add_argument("--old", required=True)
    parser.add_argument("--new", required=True)
    parser.add_argument("--train-out", required=True)
    parser.add_argument("--holdout-out", required=True)
    args = parser.parse_args()

    HoldoutSplitter().run(args.old, args.new, args.train_out, args.holdout_out)


if __name__ == "__main__":
    main()