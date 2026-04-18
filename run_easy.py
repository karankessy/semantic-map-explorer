#!/usr/bin/env python3
"""
Easy runner for Semantic Map Explorer.

Examples:
  python run_easy.py
  python run_easy.py --preset strict
  python run_easy.py --method tsne --query "possible SQL injection"
"""

import argparse

from main import run_pipeline


PRESETS = {
    "balanced": {
        "min_similarity": 0.25,
        "shortlist_factor": 4,
        "mutual_knn": True,
        "edge_neighbors": 3,
        "entropy_temp": 0.75,
    },
    "strict": {
        "min_similarity": 0.32,
        "shortlist_factor": 5,
        "mutual_knn": True,
        "edge_neighbors": 2,
        "entropy_temp": 0.70,
    },
    "exploratory": {
        "min_similarity": 0.18,
        "shortlist_factor": 3,
        "mutual_knn": False,
        "edge_neighbors": 4,
        "entropy_temp": 0.90,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Easy runner for Semantic Map Explorer")
    parser.add_argument("--method", choices=["umap", "tsne"], default="umap")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--query", type=str, default=None)
    parser.add_argument(
        "--preset",
        choices=["balanced", "strict", "exploratory"],
        default="balanced",
        help="Graph/entropy tuning preset",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PRESETS[args.preset]

    print(f"Running preset: {args.preset}")
    print(
        "Settings: "
        f"min_sim={cfg['min_similarity']}, "
        f"shortlist_factor={cfg['shortlist_factor']}, "
        f"mutual_knn={cfg['mutual_knn']}, "
        f"edge_neighbors={cfg['edge_neighbors']}, "
        f"entropy_temp={cfg['entropy_temp']}"
    )

    run_pipeline(
        method=args.method,
        k=args.k,
        query=args.query,
        min_similarity=cfg["min_similarity"],
        shortlist_factor=cfg["shortlist_factor"],
        mutual_knn=cfg["mutual_knn"],
        edge_neighbors=cfg["edge_neighbors"],
        entropy_temp=cfg["entropy_temp"],
    )


if __name__ == "__main__":
    main()
