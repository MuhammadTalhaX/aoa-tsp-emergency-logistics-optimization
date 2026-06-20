"""TSP algorithms for Emergency Logistics Optimization.

Implemented algorithms:
1. Nearest Neighbor construction (fast heuristic)
2. 2-Opt local search improvement
3. Held-Karp Dynamic Programming (exact solution for small networks)
"""

from __future__ import annotations

from dataclasses import dataclass
from math import inf, isinf
from typing import Dict, List, Optional, Sequence, Tuple

CostMatrix = List[List[float]]
Route = List[int]


@dataclass(frozen=True)
class StepTrace:
    """One step in route construction."""

    step_no: int
    current_city: int
    selected_city: int
    edge_cost: float
    route_so_far: Route


@dataclass(frozen=True)
class TSPResult:
    """Standard result returned by all TSP solvers."""

    algorithm: str
    route: Route
    total_cost: float
    trace: Tuple[StepTrace, ...] = ()
    improvement_count: int = 0


def route_cost(route: Sequence[int], cost: CostMatrix) -> float:
    """Calculate total cost of a complete route.

    A valid TSP route should start and end at the same city.
    """
    total = 0.0
    for a, b in zip(route, route[1:]):
        edge_cost = cost[a][b]
        if isinf(edge_cost):
            return inf
        total += edge_cost
    return total


def nearest_neighbor_tsp(cost: CostMatrix, start: int = 0) -> TSPResult:
    """Build a feasible route using the Nearest Neighbor heuristic.

    At every step, the algorithm moves to the nearest unvisited city.
    Time complexity: O(n^2)
    Space complexity: O(n)
    """
    n = len(cost)
    if not 0 <= start < n:
        raise ValueError("start index is outside the matrix range")

    unvisited = set(range(n))
    unvisited.remove(start)
    route: Route = [start]
    current = start
    trace: List[StepTrace] = []
    step_no = 1

    while unvisited:
        selected = min(unvisited, key=lambda city: cost[current][city])
        selected_cost = cost[current][selected]
        # If the cheapest remaining edge is blocked/infinite, we still append it here.
        # The later 2-Opt phase may repair this locally bad greedy choice by
        # reversing a segment and avoiding the blocked road. Final validation will
        # reject the route if any unavailable edge still remains.
        route.append(selected)
        unvisited.remove(selected)
        trace.append(
            StepTrace(
                step_no=step_no,
                current_city=current,
                selected_city=selected,
                edge_cost=selected_cost,
                route_so_far=route.copy(),
            )
        )
        current = selected
        step_no += 1

    # Return to the start hub. If this edge is unavailable, 2-Opt may still repair
    # the final cycle. The validation layer will catch unrepaired blocked edges.
    route.append(start)
    return TSPResult(
        algorithm="Nearest Neighbor",
        route=route,
        total_cost=route_cost(route, cost),
        trace=tuple(trace),
    )


def two_opt(route: Route, cost: CostMatrix) -> TSPResult:
    """Improve a TSP route using the 2-Opt local search method.

    2-Opt tries to remove inefficient crossings by reversing route segments.
    It improves the heuristic route but does not guarantee global optimality.
    """
    if len(route) < 4:
        return TSPResult("2-Opt", route.copy(), route_cost(route, cost), improvement_count=0)

    best_route = route.copy()
    improved = True
    improvement_count = 0

    while improved:
        improved = False
        for i in range(1, len(best_route) - 2):
            for j in range(i + 1, len(best_route) - 1):
                if j - i == 1:
                    # Adjacent edges do not create a useful 2-opt reversal.
                    continue

                a, b = best_route[i - 1], best_route[i]
                c, d = best_route[j], best_route[j + 1]
                old_cost = cost[a][b] + cost[c][d]
                new_cost = cost[a][c] + cost[b][d]

                if new_cost < old_cost:
                    best_route[i : j + 1] = reversed(best_route[i : j + 1])
                    improvement_count += 1
                    improved = True

    return TSPResult(
        algorithm="Nearest Neighbor + 2-Opt",
        route=best_route,
        total_cost=route_cost(best_route, cost),
        improvement_count=improvement_count,
    )


def heuristic_tsp(cost: CostMatrix, start: int = 0) -> Tuple[TSPResult, TSPResult]:
    """Run Nearest Neighbor first, then apply 2-Opt improvement."""
    initial = nearest_neighbor_tsp(cost, start=start)
    improved = two_opt(initial.route, cost)
    return initial, improved


def held_karp_tsp(cost: CostMatrix, start: int = 0) -> TSPResult:
    """Find the exact optimal TSP route using Held-Karp Dynamic Programming.

    Time complexity: O(n^2 * 2^n)
    Space complexity: O(n * 2^n)

    This is exact, but it should only be used for small or medium networks.
    """
    n = len(cost)
    if n == 0:
        raise ValueError("cost matrix is empty")
    if not 0 <= start < n:
        raise ValueError("start index is outside the matrix range")

    start_mask = 1 << start
    full_mask = (1 << n) - 1

    # dp[(mask, last)] = (minimum_cost, parent_city)
    dp: Dict[Tuple[int, int], Tuple[float, Optional[int]]] = {(start_mask, start): (0.0, None)}

    for mask in range(1 << n):
        if not (mask & start_mask):
            continue

        states = [(last, value) for (state_mask, last), value in dp.items() if state_mask == mask]
        for last, (current_cost, _) in states:
            for nxt in range(n):
                if mask & (1 << nxt):
                    continue
                edge_cost = cost[last][nxt]
                if isinf(edge_cost):
                    continue

                new_mask = mask | (1 << nxt)
                new_cost = current_cost + edge_cost
                key = (new_mask, nxt)
                if key not in dp or new_cost < dp[key][0]:
                    dp[key] = (new_cost, last)

    best_cost = inf
    best_last: Optional[int] = None

    for last in range(n):
        key = (full_mask, last)
        if key not in dp or isinf(cost[last][start]):
            continue
        candidate_cost = dp[key][0] + cost[last][start]
        if candidate_cost < best_cost:
            best_cost = candidate_cost
            best_last = last

    if best_last is None:
        raise ValueError("No complete feasible TSP tour exists for the given graph.")

    # Reconstruct route from DP parents.
    route_reversed: Route = []
    mask = full_mask
    last = best_last
    while last is not None:
        route_reversed.append(last)
        _, parent = dp[(mask, last)]
        if parent is None:
            break
        mask ^= 1 << last
        last = parent

    route = list(reversed(route_reversed))
    route.append(start)

    return TSPResult(
        algorithm="Held-Karp Dynamic Programming",
        route=route,
        total_cost=best_cost,
    )
