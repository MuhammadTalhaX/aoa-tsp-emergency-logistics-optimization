"""Graph and matrix utilities for Emergency Logistics TSP."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from math import inf
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

CostMatrix = List[List[float]]
Edge = Tuple[int, int]


@dataclass
class EmergencyNetwork:
    """Represents the emergency logistics city/hospital network."""

    city_names: List[str]
    cost_matrix: CostMatrix

    def __post_init__(self) -> None:
        self.validate_matrix()

    @property
    def size(self) -> int:
        return len(self.city_names)

    def validate_matrix(self) -> None:
        n = len(self.city_names)
        if n == 0:
            raise ValueError("At least one city is required.")
        if len(self.cost_matrix) != n:
            raise ValueError("Cost matrix row count must match number of cities.")
        for row in self.cost_matrix:
            if len(row) != n:
                raise ValueError("Cost matrix must be square.")
        for i in range(n):
            if self.cost_matrix[i][i] != 0:
                raise ValueError("Diagonal values must be 0 because city-to-itself cost is 0.")

    def city_index(self, name_or_index: str) -> int:
        """Return city index by city name or numeric string."""
        if name_or_index.isdigit():
            idx = int(name_or_index)
            if 0 <= idx < self.size:
                return idx
            raise ValueError(f"City index {idx} is outside the valid range.")

        normalized = name_or_index.strip().lower()
        for idx, name in enumerate(self.city_names):
            if name.lower() == normalized:
                return idx
        raise ValueError(f"Unknown city: {name_or_index}")

    def route_names(self, route: Sequence[int]) -> List[str]:
        return [self.city_names[i] for i in route]

    def copy_with_blocked_edges(self, blocked_edges: Iterable[Edge]) -> "EmergencyNetwork":
        """Return a new network where selected roads are blocked using infinity cost."""
        new_matrix = [row.copy() for row in self.cost_matrix]
        for a, b in blocked_edges:
            new_matrix[a][b] = inf
            new_matrix[b][a] = inf
        return EmergencyNetwork(self.city_names.copy(), new_matrix)

    @staticmethod
    def sample_pakistan_network() -> "EmergencyNetwork":
        """Sample network from the CCP report.

        Cities: Karachi, Hyderabad, Nawabshah, Sukkur, Larkana
        """
        cities = ["Karachi", "Hyderabad", "Nawabshah", "Sukkur", "Larkana"]
        matrix = [
            [0, 160, 275, 475, 455],
            [160, 0, 145, 315, 395],
            [275, 145, 0, 190, 250],
            [475, 315, 190, 0, 85],
            [455, 395, 250, 85, 0],
        ]
        return EmergencyNetwork(cities, matrix)

    @staticmethod
    def from_csv(path: str | Path) -> "EmergencyNetwork":
        """Load city names and cost matrix from CSV.

        Expected CSV format:
        City,Karachi,Hyderabad,Nawabshah
        Karachi,0,160,275
        Hyderabad,160,0,145
        Nawabshah,275,145,0
        """
        path = Path(path)
        with path.open(newline="", encoding="utf-8") as file:
            reader = list(csv.reader(file))

        if not reader or len(reader[0]) < 2:
            raise ValueError("CSV must contain a header row with city names.")

        city_names = [name.strip() for name in reader[0][1:]]
        matrix: CostMatrix = []

        for row in reader[1:]:
            if len(row) != len(city_names) + 1:
                raise ValueError("Each CSV row must contain one label plus all matrix values.")
            values: List[float] = []
            for value in row[1:]:
                cleaned = value.strip().lower()
                if cleaned in {"inf", "infinity", "blocked", "x"}:
                    values.append(inf)
                else:
                    values.append(float(value))
            matrix.append(values)

        return EmergencyNetwork(city_names, matrix)


def combined_emergency_weight(
    distance: CostMatrix,
    time: CostMatrix,
    fuel: CostMatrix,
    risk: CostMatrix,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0,
    delta: float = 1.0,
) -> CostMatrix:
    """Create a weighted emergency score matrix.

    W(i,j) = alpha*distance + beta*time + gamma*fuel + delta*risk
    """
    n = len(distance)
    output: CostMatrix = [[0.0 for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            output[i][j] = (
                alpha * distance[i][j]
                + beta * time[i][j]
                + gamma * fuel[i][j]
                + delta * risk[i][j]
            )
    return output
