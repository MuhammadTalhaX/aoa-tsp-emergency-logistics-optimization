"""Main CLI for TSP Emergency Logistics Optimization.

Run examples:
    python main.py --algorithm compare --visualize
    python main.py --algorithm heuristic --start Karachi
    python main.py --algorithm compare --block Sukkur,Larkana --visualize
    python main.py --csv data/sample_network.csv --algorithm exact
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

from src.algorithms import held_karp_tsp, heuristic_tsp
from src.graph import EmergencyNetwork
from src.reporting import print_matrix, print_result, print_trace, print_validation
from src.validator import validate_route
from src.visualization import plot_route


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TSP Emergency Logistics Optimization")
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Optional CSV file path for a custom cost matrix. If omitted, sample Pakistan network is used.",
    )
    parser.add_argument(
        "--algorithm",
        choices=["heuristic", "exact", "compare"],
        default="compare",
        help="Choose route algorithm.",
    )
    parser.add_argument(
        "--start",
        type=str,
        default="Karachi",
        help="Starting hub name or index. Default: Karachi.",
    )
    parser.add_argument(
        "--block",
        action="append",
        default=[],
        help="Block an undirected road using 'CityA,CityB'. Can be used multiple times.",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Save route visualization as PNG.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/optimized_route.png",
        help="Output PNG path when --visualize is used.",
    )
    return parser.parse_args()


def parse_blocked_edges(network: EmergencyNetwork, raw_blocks: List[str]) -> List[Tuple[int, int]]:
    blocked_edges: List[Tuple[int, int]] = []
    for raw in raw_blocks:
        parts = [part.strip() for part in raw.split(",")]
        if len(parts) != 2:
            raise ValueError("Blocked road must be written as 'CityA,CityB'.")
        a = network.city_index(parts[0])
        b = network.city_index(parts[1])
        blocked_edges.append((a, b))
    return blocked_edges


def main() -> None:
    args = parse_args()

    if args.csv:
        network = EmergencyNetwork.from_csv(args.csv)
    else:
        network = EmergencyNetwork.sample_pakistan_network()

    blocked_edges = parse_blocked_edges(network, args.block)
    if blocked_edges:
        network = network.copy_with_blocked_edges(blocked_edges)

    start = network.city_index(args.start)

    print("=" * 70)
    print("TSP EMERGENCY LOGISTICS OPTIMIZATION")
    print("=" * 70)
    print(f"Starting Distribution Hub: {network.city_names[start]}")

    if blocked_edges:
        blocked_text = [f"{network.city_names[a]} <-> {network.city_names[b]}" for a, b in blocked_edges]
        print(f"Blocked Roads: {', '.join(blocked_text)}")

    print_matrix(network)

    selected_route = None

    if args.algorithm in {"heuristic", "compare"}:
        nearest_result, improved_result = heuristic_tsp(network.cost_matrix, start=start)
        print_trace(network, nearest_result.trace)
        print_result(network, nearest_result)
        print_result(network, improved_result)

        validation = validate_route(improved_result.route, network.size, start, network.cost_matrix)
        print_validation(validation)
        selected_route = improved_result.route

    if args.algorithm in {"exact", "compare"}:
        if network.size > 18:
            print("\nHeld-Karp exact method skipped because network size is too large for practical execution.")
        else:
            exact_result = held_karp_tsp(network.cost_matrix, start=start)
            print_result(network, exact_result)

            validation = validate_route(exact_result.route, network.size, start, network.cost_matrix)
            print_validation(validation)
            selected_route = exact_result.route

    if args.visualize and selected_route:
        output_path = plot_route(network, selected_route, Path(args.output))
        print(f"\nVisualization saved at: {output_path}")


if __name__ == "__main__":
    main()
