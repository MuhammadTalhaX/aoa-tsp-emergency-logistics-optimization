"""Route visualization for Emergency Logistics TSP."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .graph import EmergencyNetwork

CoordinateMap = Dict[str, Tuple[float, float]]


PAKISTAN_SAMPLE_COORDINATES: CoordinateMap = {
    "Karachi": (0.0, 0.0),
    "Hyderabad": (1.0, 2.0),
    "Nawabshah": (2.7, 1.0),
    "Sukkur": (4.2, 2.0),
    "Larkana": (5.2, 0.0),
}


def _circular_layout(names: Sequence[str]) -> CoordinateMap:
    n = len(names)
    coordinates: CoordinateMap = {}
    for idx, name in enumerate(names):
        angle = 2 * math.pi * idx / n
        coordinates[name] = (math.cos(angle), math.sin(angle))
    return coordinates


def plot_route(
    network: EmergencyNetwork,
    route: Sequence[int],
    output_path: str | Path,
    coordinates: Optional[CoordinateMap] = None,
) -> Path:
    """Save a PNG visualization of the weighted graph and selected TSP route."""
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if coordinates is None:
        if all(city in PAKISTAN_SAMPLE_COORDINATES for city in network.city_names):
            coordinates = PAKISTAN_SAMPLE_COORDINATES
        else:
            coordinates = _circular_layout(network.city_names)

    route_edges = {tuple(sorted((a, b))) for a, b in zip(route, route[1:])}

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_title("TSP Emergency Logistics Optimized Route")
    ax.axis("off")

    # Draw all available graph edges.
    for i, city_a in enumerate(network.city_names):
        x1, y1 = coordinates[city_a]
        for j in range(i + 1, network.size):
            city_b = network.city_names[j]
            x2, y2 = coordinates[city_b]
            edge_cost = network.cost_matrix[i][j]
            if edge_cost == float("inf"):
                continue

            is_route_edge = tuple(sorted((i, j))) in route_edges
            linewidth = 3.0 if is_route_edge else 0.8
            alpha = 0.95 if is_route_edge else 0.25
            ax.plot([x1, x2], [y1, y2], linewidth=linewidth, alpha=alpha)

            label_x = (x1 + x2) / 2
            label_y = (y1 + y2) / 2
            ax.text(label_x, label_y, str(int(edge_cost)), fontsize=8, ha="center", va="center")

    # Draw city nodes.
    for idx, city in enumerate(network.city_names):
        x, y = coordinates[city]
        ax.scatter(x, y, s=900)
        label = f"{idx}: {city}"
        ax.text(x, y, label, ha="center", va="center", fontsize=9, fontweight="bold")

    route_names = " -> ".join(network.route_names(route))
    ax.text(0.5, -0.08, route_names, transform=ax.transAxes, ha="center", fontsize=10)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path
