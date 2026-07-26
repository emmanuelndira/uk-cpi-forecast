#!/usr/bin/env python3
"""Entry point: reproduce the entire analysis from the command line.

    python run.py                 # uses config/config.yaml
    python run.py --config x.yaml # override

Everything the pipeline needs comes from the config and the committed raw CSV,
so a fresh clone reproduces identical figures and metrics.
"""
import argparse

from src.pipeline import run


def main():
    parser = argparse.ArgumentParser(description="UK CPI forecasting pipeline")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
