"""Console reporting helpers."""

from __future__ import annotations

from math import isinf
from typing import Iterable, Sequence

from .algorithms import StepTrace, TSPResult
from .graph import EmergencyNetwork
from .validator import ValidationReport


def route_to_text(network: EmergencyNetwork, route: Sequence[int]) -> str:
    return " -> ".join(network.route_names(route))


def print_matrix(network: EmergencyNetwork) -> None:
    width = 12
    print("\nCost Matrix")
    print("".ljust(width), end="")
    for name in network.city_names:
        print(name[:10].ljust(width), end="")
    print()

    for row_name, row in zip(network.city_names, network.cost_matrix):
        print(row_name[:10].ljust(width), end="")
        for value in row:
            text = "INF" if value == float("inf") else str(int(value))
            print(text.ljust(width), end="")
        print()


def print_trace(network: EmergencyNetwork, trace: Iterable[StepTrace]) -> None:
    print("\nNearest Neighbor Execution Trace")
    print("Step | Current      | Selected     | Cost | Route So Far")
    print("-----+--------------+--------------+------+------------------------------")
    for item in trace:
        print(
            f"{item.step_no:<4} | "
            f"{network.city_names[item.current_city]:<12} | "
            f"{network.city_names[item.selected_city]:<12} | "
            f"{('INF' if isinf(item.edge_cost) else int(item.edge_cost))!s:<4} | "
            f"{route_to_text(network, item.route_so_far)}"
        )


def print_result(network: EmergencyNetwork, result: TSPResult) -> None:
    print(f"\nAlgorithm: {result.algorithm}")
    print(f"Route: {route_to_text(network, result.route)}")
    cost_text = "INF" if isinf(result.total_cost) else str(int(result.total_cost))
    print(f"Total Cost: {cost_text}")
    if result.improvement_count:
        print(f"2-Opt Improvements Applied: {result.improvement_count}")


def print_validation(validation: ValidationReport) -> None:
    print("\nValidation")
    print(f"Valid Route: {'YES' if validation.is_valid else 'NO'}")
    cost_text = "INF" if isinf(validation.calculated_cost) else str(int(validation.calculated_cost))
    print(f"Calculated Cost: {cost_text}")
    if validation.errors:
        print("Errors:")
        for error in validation.errors:
            print(f"- {error}")
