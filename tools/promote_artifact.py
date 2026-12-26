#!/usr/bin/env python3
"""CLI utility to add lifecycle aliases (staging/production/etc.) to W&B artifacts."""

import argparse

from treemort.utils.wandb_utils import promote_artifact_alias


def parse_args():
    parser = argparse.ArgumentParser(description="Promote a W&B artifact by adding an alias.")
    parser.add_argument("--artifact", required=True, help="Artifact reference e.g. entity/project/model:version")
    parser.add_argument("--alias", required=True, help="Alias to add (e.g., staging, production)")
    parser.add_argument("--type", default="model", choices=["model", "dataset"], help="Artifact type")
    return parser.parse_args()


def main():
    args = parse_args()
    promote_artifact_alias(args.artifact, args.alias, artifact_type=args.type)


if __name__ == "__main__":
    main()
