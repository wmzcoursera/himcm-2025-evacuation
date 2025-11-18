from datetime import datetime
from typing import Dict, List

from floor_config import FloorConfig, load_single_config
from ortools.constraint_solver import routing_enums_pb2, pywrapcp

# ====== PHYSICAL PARAMETERS & SERVICE TYPES (same as before) ======
WALK_SPEED = 1.4
BASE_VICTIM_TIME = 60.0
STAIR_CLEAR_TIME = 8.0
STAIR_VICTIM_FACTOR = 2.0

SERVICE_BY_TYPE = {
    "office":      32.5,
    "daycare":     75.0,
    "exam":        42.5,
    "lab":         75.0,
    "drug":        95.0,
    "storage":     55.0,
    "washroom":    25.0,
    "auditorium": 150.0,
    "kantina":    100.0,
}

def manhattan(p, q):
    x1, y1 = p
    x2, y2 = q
    return abs(x1 - x2) + abs(y1 - y2)

def travel_time_seconds(a_label, b_label, config: FloorConfig, kids_per_room: Dict[str, int]) -> float:
    if a_label == config.outside_label:
        return 0.0

    if b_label == config.outside_label:
        pa = config.coords[a_label]
        d_min = min(manhattan(pa, e) for e in config.exit_points)
        corridor_time = d_min / WALK_SPEED
        has_victim_here = kids_per_room.get(a_label, 0) > 0
        stair_time = STAIR_CLEAR_TIME * (STAIR_VICTIM_FACTOR if has_victim_here else 1.0)
        return corridor_time + stair_time

    if a_label == b_label:
        return 0.0

    pa = config.coords[a_label]
    pb = config.coords[b_label]
    return manhattan(pa, pb) / WALK_SPEED

def build_cost_matrix(config: FloorConfig, node_labels: List[str], kids_per_room: Dict[str, int]):
    n = len(node_labels)
    cost = [[0.0 for _ in range(n)] for __ in range(n)]
    for i, li in enumerate(node_labels):
        for j, lj in enumerate(node_labels):
            cost[i][j] = travel_time_seconds(li, lj, config, kids_per_room)
    return cost

def build_service_times(config: FloorConfig, kids_per_room: Dict[str, int], smoke_level: str):
    if smoke_level not in ("clear", "heavy"):
        raise ValueError("smoke_level must be 'clear' or 'heavy'")
    smoke_factor = 1.0 if smoke_level == "clear" else 2.0

    service = {
        config.depot_label: 0.0,
        config.outside_label: 0.0,
    }
    for r in config.rooms:
        base_si = SERVICE_BY_TYPE[config.room_types[r]]
        k = kids_per_room.get(r, 0)
        extra = k * BASE_VICTIM_TIME * smoke_factor
        service[r] = base_si + extra
    return service

def solve_floor_sweep(config: FloorConfig, num_responders: int,
                      kids_per_room: Dict[str, int], smoke_level: str = "clear"):
    node_labels = [config.depot_label] + config.rooms + [config.outside_label]
    n_nodes = len(node_labels)

    cost_matrix = build_cost_matrix(config, node_labels, kids_per_room)
    service_map = build_service_times(config, kids_per_room, smoke_level)
    service_by_node = [service_map.get(lbl, 0.0) for lbl in node_labels]

    num_vehicles = num_responders
    depot_id = node_labels.index(config.depot_label)
    outside_id = node_labels.index(config.outside_label)

    manager = pywrapcp.RoutingIndexManager(
        n_nodes,
        num_vehicles,
        [depot_id] * num_vehicles,
        [outside_id] * num_vehicles,
    )
    routing = pywrapcp.RoutingModel(manager)

    def time_callback(from_index, to_index):
        i = manager.IndexToNode(from_index)
        j = manager.IndexToNode(to_index)
        travel = cost_matrix[i][j]
        service = service_by_node[j]
        return int(round(travel + service))

    transit_cb_index = routing.RegisterTransitCallback(time_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_cb_index)

    routing.AddDimension(
        transit_cb_index,
        slack_max=0,
        capacity=1_000_000,
        fix_start_cumul_to_zero=True,
        name="Time",
    )
    time_dim = routing.GetDimensionOrDie("Time")
    time_dim.SetGlobalSpanCostCoefficient(1)

    end_indices = {routing.End(v) for v in range(num_vehicles)}
    victim_rooms = [r for r, k in kids_per_room.items() if k > 0]

    for r in victim_rooms:
        if r not in config.rooms:
            continue
        room_node_id = node_labels.index(r)
        room_index = manager.NodeToIndex(room_node_id)
        next_var = routing.NextVar(room_index)
        for idx in range(routing.Size()):
            if idx not in end_indices:
                next_var.RemoveValue(idx)

    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_params.time_limit.FromSeconds(10)

    solution = routing.SolveWithParameters(search_params)
    if not solution:
        raise RuntimeError(f"No solution found for {config.name}.")

    def extract_route(v):
        index = routing.Start(v)
        nodes, times = [], []
        while not routing.IsEnd(index):
            node_id = manager.IndexToNode(index)
            t = solution.Value(time_dim.CumulVar(index))
            nodes.append(node_labels[node_id])
            times.append(t)
            index = solution.Value(routing.NextVar(index))
        node_id = manager.IndexToNode(index)
        t = solution.Value(time_dim.CumulVar(index))
        nodes.append(node_labels[node_id])
        times.append(t)
        return nodes, times

    makespan = 0
    for v in range(num_responders):
        nodes, times = extract_route(v)
        duration = times[-1]
        makespan = max(makespan, duration)
        print(f"\nResponder {v} route:")
        for lbl, tt in zip(nodes, times):
            svc = service_map.get(lbl, 0.0)
            print(f"  {lbl:<12s} t={tt:6d}s (service={svc:5.1f}s)")
        print(f"Responder {v} duration: {duration}s")

    print(f"\n*** MAKESPAN for {config.name} = {makespan}s ***")
    return makespan

if __name__ == "__main__":
    # Load your YAML config
    B2_F1 = load_single_config("B2F1.yaml", name="B2_Floor1")

    kids = {}  # no victims to start
    solve_floor_sweep(B2_F1, num_responders=2, kids_per_room=kids, smoke_level="clear")
    print("Program has been successfully run.")
