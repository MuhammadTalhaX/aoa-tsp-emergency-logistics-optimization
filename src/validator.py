"""Validation utilities for TSP emergency logistics routes."""

from __future__ import annotations

from dataclasses import dataclass
from math import inf, isinf
from typing import List, Sequence

from .algorithms import route_cost


@dataclass(frozen=True)
class ValidationReport:
    is_valid: bool
    errors: List[str]
    calculated_cost: float


def validate_route(route: Sequence[int], city_count: int, start: int, cost_matrix: List[List[float]]) -> ValidationReport:
    """Validate that the route satisfies TSP CCP rules."""
    errors: List[str] = []

    if not route:
        errors.append("Route is empty.")
        return ValidationReport(False, errors, inf)

    if route[0] != start:
        errors.append("Route does not start from the selected distribution hub.")
    if route[-1] != start:
        errors.append("Route does not return to the selected distribution hub.")

    middle = list(route[1:-1])
    expected_middle = set(range(city_count)) - {start}

    if set(middle) != expected_middle:
        errors.append("Route does not visit every required city exactly once.")
    if len(middle) != len(set(middle)):
        errors.append("Route contains duplicate city visits.")

    for a, b in zip(route, route[1:]):
        if isinf(cost_matrix[a][b]):
            errors.append(f"Blocked or unavailable road used between index {a} and index {b}.")

    calculated_cost = route_cost(route, cost_matrix)
    return ValidationReport(is_valid=len(errors) == 0, errors=errors, calculated_cost=calculated_cost)
