from src.algorithms import held_karp_tsp, heuristic_tsp, route_cost
from src.graph import EmergencyNetwork
from src.validator import validate_route


def test_sample_network_heuristic_cost():
    network = EmergencyNetwork.sample_pakistan_network()
    nearest, improved = heuristic_tsp(network.cost_matrix, start=0)
    assert nearest.total_cost == 1035
    assert improved.total_cost == 1035
    assert improved.route == [0, 1, 2, 3, 4, 0]


def test_sample_network_held_karp_cost():
    network = EmergencyNetwork.sample_pakistan_network()
    result = held_karp_tsp(network.cost_matrix, start=0)
    assert result.total_cost == 1035
    assert route_cost(result.route, network.cost_matrix) == 1035


def test_validation_passes_for_optimized_route():
    network = EmergencyNetwork.sample_pakistan_network()
    _, improved = heuristic_tsp(network.cost_matrix, start=0)
    validation = validate_route(improved.route, network.size, 0, network.cost_matrix)
    assert validation.is_valid
    assert validation.calculated_cost == 1035


def test_blocked_edge_is_avoided():
    network = EmergencyNetwork.sample_pakistan_network()
    # Block direct Sukkur-Larkana edge used by the normal shortest route.
    blocked = network.copy_with_blocked_edges([(3, 4)])
    _, improved = heuristic_tsp(blocked.cost_matrix, start=0)
    route_edges = {tuple(sorted(edge)) for edge in zip(improved.route, improved.route[1:])}
    assert (3, 4) not in route_edges
