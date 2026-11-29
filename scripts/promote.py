import argparse

from rental_pricing.promote import Promoter


def main():
    parser = argparse.ArgumentParser(description="Promote the challenger if it beats the champion.")
    parser.add_argument("--holdout", required=True)
    args = parser.parse_args()

    Promoter().run(args.holdout)


if __name__ == "__main__":
    main()