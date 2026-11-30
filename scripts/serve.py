import argparse

from rental_pricing.model_loader import DEFAULT_MODEL_URI
from rental_pricing.service import PricingService


def main():
    parser = argparse.ArgumentParser(description="Start the online pricing service.")
    parser.add_argument("--model-uri", default=DEFAULT_MODEL_URI)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    PricingService(args.model_uri).run(args.host, args.port)


if __name__ == "__main__":
    main()