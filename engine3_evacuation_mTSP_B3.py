from datetime import datetime
from typing import Dict, List, Any
import math  # needed for exp/log in ODE helpers

import pandas as pd
from floor_config import FloorConfig, load_single_config
from ortools.constraint_solver import routing_enums_pb2, pywrapcp

# ====== PHYSICAL PARAMETERS & SERVICE TYPES ======
WALK_SPEED = 1.4                # m/s (baseline clear-air walking speed v0)
BASE_VICTIM_TIME = 60.0         # seconds per victim (clear)
STAIR_CLEAR_TIME = 8.0          # extra seconds to go through stair in clear
STAIR_VICTIM_FACTOR = 2.0       # stair time multiplier when carrying a victim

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

# ====== ODE-BASED SMOKE MODEL ======
ODE_T_END_EST = 180.0  # rough sweep horizon in seconds for one floor


def smoke_S_of_t(t: float, alpha: float, beta: float) -> float:
    """Smoke level S(t) for dS/dt = alpha - beta*S, S(0)=0."""
    if beta <= 0.0:
        # No clearance; simple linear growth as a fallback.
        return alpha * t
    return (alpha / beta) * (1.0 - math.exp(-beta * t))


def smoke_params_from_level(smoke_level: str):
    """
    Map qualitative smoke level to (alpha, beta, k) for ODE model.
    alpha: smoke generation rate
    beta: clearance/ventilation rate
    k:    sensitivity of speed to smoke
    """
    if smoke_level == "clear":
        # Essentially no smoke impact on speed.
        return dict(alpha=0.0, beta=0.01, k=0.0)
    elif smoke_level == "moderate":
        # Moderate buildup; mild visibility loss.
        return dict(alpha=0.03, beta=0.02, k=0.8)
    elif smoke_level == "heavy":
        # Faster buildup and stronger slowdown.
        return dict(alpha=0.06, beta=0.03, k=1.2)
    else:
        raise ValueError(f"Unknown smoke_level '{smoke_level}' for ODE model.")


def movement_slowdown_factor(smoke_level: str,
                             T_end: float = ODE_T_END_EST) -> float:
    """
    Compute the time slowdown factor φ_sigma = v0 / v_eff >= 1
    for a given smoke_level over [0, T_end], using midpoint approximation:
        S̄ ≈ S(T_end/2), v_eff = v0 * exp(-k S̄),
        φ = 1 / (v_eff / v0) = exp(k S̄)
    For 'clear', this returns 1.0 (no slowdown).
    """
    params = smoke_params_from_level(smoke_level)
    alpha = params["alpha"]
    beta = params["beta"]
    k = params["k"]

    # If no smoke effect, return 1
    if alpha == 0.0 or k == 0.0:
        return 1.0

    S_avg = smoke_S_of_t(T_end / 2.0, alpha, beta)
    speed_factor = math.exp(-k * S_avg)   # v_eff / v0
    if speed_factor <= 0.0:
        # Degenerate: treat as extremely slow / impassable
        return float("inf")

    time_factor = 1.0 / speed_factor      # φ_sigma >= 1
    return time_factor


# --------------------------
# GEOMETRY / TRAVEL TIME
# --------------------------
def manhattan(p, q):
    x1, y1 = p
    x2, y2 = q
    return abs(x1 - x2) + abs(y1 - y2)


def travel_time_seconds(a_label: str,
                        b_label: str,
                        config: FloorConfig,
                        kids_per_room: Dict[str, int],
                        move_factor: float) -> float:
    """
    Travel time from node a -> node b (movement only, no service),
    with ODE-based slowdown applied via move_factor.
    """
    if a_label == config.outside_label:
        return 0.0

    # Going to OUTSIDE = walk to nearest exit + stair traversal
    if b_label == config.outside_label:
        pa = config.coords[a_label]
        d_min = min(manhattan(pa, e) for e in config.exit_points)
        corridor_time = d_min / WALK_SPEED

        has_victim_here = kids_per_room.get(a_label, 0) > 0
        stair_time = STAIR_CLEAR_TIME * (STAIR_VICTIM_FACTOR if has_victim_here else 1.0)

        # Apply smoke slowdown to both corridor and stair movement
        return (corridor_time + stair_time) * move_factor

    if a_label == b_label:
        return 0.0

    pa = config.coords[a_label]
    pb = config.coords[b_label]
    walking_time = manhattan(pa, pb) / WALK_SPEED
    return walking_time * move_factor


def build_cost_matrix(config: FloorConfig,
                      node_labels: List[str],
                      kids_per_room: Dict[str, int],
                      move_factor: float):
    """
    Build a cost (movement-only) matrix using ODE-based slowdown.
    Not used directly in the routing callback (we recompute there for segment logs),
    but kept for completeness/debugging.
    """
    n = len(node_labels)
    cost = [[0.0 for _ in range(n)] for __ in range(n)]
    for i, li in enumerate(node_labels):
        for j, lj in enumerate(node_labels):
            cost[i][j] = travel_time_seconds(li, lj, config, kids_per_room, move_factor)
    return cost


def build_service_times(config: FloorConfig,
                        kids_per_room: Dict[str, int],
                        smoke_level: str):
    """
    Build service time map (base + victim component at each room).
    We keep a simple discrete factor for victim handling:
      - clear:    1.0 * BASE_VICTIM_TIME
      - moderate: 1.5 * BASE_VICTIM_TIME
      - heavy:    2.0 * BASE_VICTIM_TIME
    This is separate from the walking slowdown given by the ODE.
    """
    if smoke_level not in ("clear", "moderate", "heavy"):
        raise ValueError("smoke_level must be 'clear', 'moderate', or 'heavy'")
    if smoke_level == "clear":
        smoke_factor = 1.0
    elif smoke_level == "moderate":
        smoke_factor = 1.5
    else:  # heavy
        smoke_factor = 2.0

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


# ==========================
# EXIT HELPERS (NEW)
# ==========================
def is_exit_label(config: FloorConfig, label: str) -> bool:
    """
    Return True if 'label' is the logical outside label or one of the
    explicit exit nodes whose coords are listed in exit_points.
    """
    if label == config.outside_label:
        return True
    c = config.coords.get(label)
    if c is None:
        return False
    for ex in config.exit_points:
        if c[0] == ex[0] and c[1] == ex[1]:
            return True
    return False


def find_nearest_exit_label(config: FloorConfig, from_label: str) -> str:
    """
    From a room (or depot) label, find the *label* of the nearest exit
    based on Manhattan distance to coords in exit_points.
    """
    pa = config.coords[from_label]
    best_dist = None
    best_coord = None

    for ex in config.exit_points:
        d = manhattan(pa, ex)
        if best_dist is None or d < best_dist:
            best_dist = d
            best_coord = ex

    # Map that coordinate back to a label in coords
    for lbl, c in config.coords.items():
        if c[0] == best_coord[0] and c[1] == best_coord[1]:
            return lbl

    # Fallback: use outside_label if something weird happens
    return config.outside_label


# --------------------------
# SHARED SEGMENT COMPONENT HELPER
# --------------------------
def compute_segment_components(a_label: str,
                               b_label: str,
                               config: FloorConfig,
                               kids_per_room: Dict[str, int],
                               service_map: Dict[str, float],
                               move_time_factor: float) -> Dict[str, float]:
    """
    Compute walking, stair, base service, victim service, and total time
    for a single leg a_label -> b_label.
    """
    # ---- Walking & stair time (baseline) ----
    if is_exit_label(config, a_label):
        # already outside / at an exit
        walking_time = 0.0
        stair_time = 0.0
    elif b_label == config.outside_label:
        # logical outside: go to NEAREST exit (min over exit_points)
        pa = config.coords[a_label]
        d_min = min(manhattan(pa, e) for e in config.exit_points)
        walking_time = d_min / WALK_SPEED

        has_victim_here = kids_per_room.get(a_label, 0) > 0
        stair_time = STAIR_CLEAR_TIME * (STAIR_VICTIM_FACTOR if has_victim_here else 1.0)
    elif is_exit_label(config, b_label):
        # specific exit label: go directly to that exit's coordinate
        pa = config.coords[a_label]
        pb = config.coords[b_label]
        walking_time = manhattan(pa, pb) / WALK_SPEED

        has_victim_here = kids_per_room.get(a_label, 0) > 0
        stair_time = STAIR_CLEAR_TIME * (STAIR_VICTIM_FACTOR if has_victim_here else 1.0)
    elif a_label == b_label:
        walking_time = 0.0
        stair_time = 0.0
    else:
        pa = config.coords[a_label]
        pb = config.coords[b_label]
        walking_time = manhattan(pa, pb) / WALK_SPEED
        stair_time = 0.0

    # Apply ODE-based slowdown to movement components
    walking_time *= move_time_factor
    stair_time *= move_time_factor

    # ---- Service time (base + victim) at destination node b_label ----
    service_total = service_map.get(b_label, 0.0)

    room_type = config.room_types.get(b_label)
    base_service = SERVICE_BY_TYPE.get(room_type, 0.0) if room_type else 0.0

    victim_service = service_total - base_service
    segment_total = walking_time + stair_time + service_total

    return {
        "walking": walking_time,
        "stair": stair_time,
        "base_service": base_service,
        "victim_service": victim_service,
        "segment_total": segment_total,
    }


# --------------------------
# HELPERS TO SUMMARIZE ROUTES / VICTIMS
# --------------------------
def summarize_routes(routes: List[Dict[str, Any]]) -> str:
    """
    Turn per-vehicle route info into a compact text summary.
    Example: "R0: Stair -> Room1 -> ExitF | R1: Stair -> Room2 -> ExitD"
    """
    if not routes:
        return "INFEASIBLE"

    parts = []
    for r in routes:
        v = r["vehicle_id"]
        path = " -> ".join(r["nodes"])
        parts.append(f"R{v}: {path}")
    return " | ".join(parts)


def summarize_victims(config: FloorConfig, kids_per_room: Dict[str, int]) -> str:
    """
    Example: "NapRoom:1; Playroom:1" or "none"
    """
    items = [
        f"{room}:{kids_per_room[room]}"
        for room in config.rooms
        if kids_per_room.get(room, 0) > 0
    ]
    return "; ".join(items) if items else "none"


# --------------------------
# CORE SOLVER (OR-TOOLS, DEFAULT)
# --------------------------
def solve_floor_sweep(
    config: FloorConfig,
    num_responders: int,
    kids_per_room: Dict[str, int],
    smoke_level: str = "clear",
    verbose: bool = True,
):
    """
    OR-Tools version (kept for generic optimization scenarios).
    Returns (makespan, routes) as before.
    """
    total_victims = sum(kids_per_room.values())

    # Logical rule: 1 victim max per responder
    if total_victims > num_responders:
        if verbose:
            print(
                f"\n[Infeasible] {config.name}: total victims={total_victims} "
                f"> responders={num_responders} (1 victim max per responder)."
            )
        return None, []

    if smoke_level not in ("clear", "moderate", "heavy"):
        raise ValueError("smoke_level must be 'clear', 'moderate', or 'heavy'")

    # ODE-based slowdown factor
    move_time_factor = movement_slowdown_factor(smoke_level, ODE_T_END_EST)

    node_labels = [config.depot_label] + config.rooms + [config.outside_label]
    n_nodes = len(node_labels)

    # Cost matrix (movement only) for debugging
    cost_matrix = build_cost_matrix(config, node_labels, kids_per_room, move_time_factor)

    # Service times (base + victim)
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

    # Per-arc component breakdown
    component_log: Dict[tuple, Dict[str, float]] = {}

    def time_callback(from_index, to_index):
        i = manager.IndexToNode(from_index)
        j = manager.IndexToNode(to_index)
        a_label = node_labels[i]
        b_label = node_labels[j]

        comp = compute_segment_components(
            a_label=a_label,
            b_label=b_label,
            config=config,
            kids_per_room=kids_per_room,
            service_map=service_map,
            move_time_factor=move_time_factor,
        )
        component_log[(a_label, b_label)] = comp
        return int(round(comp["segment_total"]))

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

    # "Must go directly to OUTSIDE after victim room" constraint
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
        if verbose:
            print(f"\n[Infeasible] OR-Tools found no solution for {config.name}.")
        return None, []

    def extract_route_with_components(v):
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

        segments = []
        total_walk = total_stair = total_bs = total_vs = 0.0

        for seg_idx, (u, w) in enumerate(zip(nodes[:-1], nodes[1:])):
            comp = component_log.get((u, w), {
                "walking": 0.0,
                "stair": 0.0,
                "base_service": 0.0,
                "victim_service": 0.0,
                "segment_total": 0.0,
            })
            walking = comp["walking"]
            stair = comp["stair"]
            base_service = comp["base_service"]
            victim_service = comp["victim_service"]
            seg_total = comp["segment_total"]

            total_walk += walking
            total_stair += stair
            total_bs += base_service
            total_vs += victim_service

            segments.append({
                "segment_index": seg_idx,
                "from_node": u,
                "to_node": w,
                "walking": walking,
                "stair": stair,
                "base_service": base_service,
                "victim_service": victim_service,
                "segment_total": seg_total,
                "cum_time_end": times[seg_idx + 1],
            })

        return nodes, times, segments, total_walk, total_stair, total_bs, total_vs

    routes: List[Dict[str, Any]] = []
    makespan = 0

    for v in range(num_responders):
        nodes, times, segments, tw, ts, tbs, tvs = extract_route_with_components(v)
        duration = times[-1]
        makespan = max(makespan, duration)
        routes.append({
            "vehicle_id": v,
            "nodes": nodes,
            "times": times,
            "segments": segments,
            "walk_time": tw,
            "stair_time": ts,
            "base_service_time": tbs,
            "victim_service_time": tvs,
        })

        if verbose:
            print(f"\nResponder {v} route:")
            for lbl, tt in zip(nodes, times):
                svc = service_map.get(lbl, 0.0)
                print(f"  {lbl:<12s} t={tt:6d}s (service={svc:5.1f}s)")
            print(f"Responder {v} duration: {duration}s")
            print(f"    walk={tw:.1f}s, stair={ts:.1f}s, "
                  f"base_service={tbs:.1f}s, victim_service={tvs:.1f}s")

    if verbose:
        print(f"\n*** MAKESPAN for {config.name} = {makespan}s ***")

    return makespan, routes


# --------------------------
# FIXED-ROUTE SOLVER (AHP-INTEGRATED)
# --------------------------
def solve_floor_sweep_fixed_routes(
    config: FloorConfig,
    num_responders: int,
    kids_per_room: Dict[str, int],
    smoke_level: str,
    route_plan: Dict[int, List[str]],
    verbose: bool = True,
):
    """
    Fixed-route version: responders follow the exact paths in route_plan.
    route_plan: {responder_id: [room1, room2, ...]} (no depot; exit is automatic).
    Returns (makespan, routes) in the same format as solve_floor_sweep().
    """
    total_victims = sum(kids_per_room.values())
    if total_victims > num_responders:
        if verbose:
            print(
                f"\n[Infeasible] {config.name}: total victims={total_victims} "
                f"> responders={num_responders} (1 victim max per responder)."
            )
        return None, []

    if smoke_level not in ("clear", "moderate", "heavy"):
        raise ValueError("smoke_level must be 'clear', 'moderate', or 'heavy'")

    move_time_factor = movement_slowdown_factor(smoke_level, ODE_T_END_EST)
    service_map = build_service_times(config, kids_per_room, smoke_level)

    depot_label = config.depot_label

    routes: List[Dict[str, Any]] = []
    makespan = 0.0

    for v in range(num_responders):
        room_seq = route_plan.get(v, [])

        # choose which node we measure exit distance from
        last_room = room_seq[-1] if room_seq else depot_label

        # pick the label of the nearest exit (Stair, ExitD, ExitE, ExitF, etc.)
        exit_label = find_nearest_exit_label(config, last_room)

        # Build full node list: depot -> rooms... -> chosen exit
        nodes = [depot_label] + room_seq + [exit_label]
        times = [0.0]  # cumulative times
        segments = []
        total_walk = total_stair = total_bs = total_vs = 0.0
        t = 0.0

        for seg_idx, (u, w) in enumerate(zip(nodes[:-1], nodes[1:])):
            comp = compute_segment_components(
                a_label=u,
                b_label=w,
                config=config,
                kids_per_room=kids_per_room,
                service_map=service_map,
                move_time_factor=move_time_factor,
            )
            walking = comp["walking"]
            stair = comp["stair"]
            base_service = comp["base_service"]
            victim_service = comp["victim_service"]
            seg_total = comp["segment_total"]

            total_walk += walking
            total_stair += stair
            total_bs += base_service
            total_vs += victim_service

            t += seg_total
            times.append(t)

            segments.append({
                "segment_index": seg_idx,
                "from_node": u,
                "to_node": w,
                "walking": walking,
                "stair": stair,
                "base_service": base_service,
                "victim_service": victim_service,
                "segment_total": seg_total,
                "cum_time_end": t,
            })

        duration = t
        makespan = max(makespan, duration)
        routes.append({
            "vehicle_id": v,
            "nodes": nodes,
            "times": times,
            "segments": segments,
            "walk_time": total_walk,
            "stair_time": total_stair,
            "base_service_time": total_bs,
            "victim_service_time": total_vs,
        })

        if verbose:
            print(f"\n[FIXED] Responder {v} route:")
            for lbl, tt in zip(nodes, times):
                svc = service_map.get(lbl, 0.0)
                print(f"  {lbl:<14s} t={int(round(tt)):6d}s (service={svc:5.1f}s)")
            print(f"[FIXED] Responder {v} duration: {duration:.1f}s")
            print(f"    walk={total_walk:.1f}s, stair={total_stair:.1f}s, "
                  f"base_service={total_bs:.1f}s, victim_service={total_vs:.1f}s")

    if verbose:
        print(f"\n*** [FIXED] MAKESPAN for {config.name} = {makespan:.1f}s ***")

    return makespan, routes


# --------------------------
# SCENARIO WRAPPER
# --------------------------
def run_scenario(
    config: FloorConfig,
    scenario_description: str,
    num_responders: int,
    kids_per_room: Dict[str, int],
    smoke_level: str,
    results_rows: List[Dict[str, Any]],
    time_log_rows: List[Dict[str, Any]],
    verbose: bool = False,
    fixed_route_plan: Dict[int, List[str]] = None,
):
    """
    Wrapper:
      - if fixed_route_plan is provided, use AHP-style fixed routes
      - otherwise, use OR-Tools optimization
      - logs summary + detailed time split into results_rows and time_log_rows
    """
    if fixed_route_plan is not None:
        makespan, routes = solve_floor_sweep_fixed_routes(
            config=config,
            num_responders=num_responders,
            kids_per_room=kids_per_room,
            smoke_level=smoke_level,
            route_plan=fixed_route_plan,
            verbose=verbose,
        )
    else:
        makespan, routes = solve_floor_sweep(
            config=config,
            num_responders=num_responders,
            kids_per_room=kids_per_room,
            smoke_level=smoke_level,
            verbose=verbose,
        )

    route_str = summarize_routes(routes)
    victims_str = summarize_victims(config, kids_per_room)

    # Scenario-level summary row
    results_rows.append({
        "scenario_description": scenario_description,
        "floor_name": config.name,
        "route": route_str,
        "total_time_sec": makespan,
        "num_responders": num_responders,
        "victims": victims_str,
        "smoke_level": smoke_level,
    })

    # Detailed time log (per responder, per leg)
    for r in routes:
        v_id = r["vehicle_id"]
        for seg in r["segments"]:
            time_log_rows.append({
                "scenario_description": scenario_description,
                "floor_name": config.name,
                "smoke_level": smoke_level,
                "num_responders": num_responders,
                "vehicle_id": v_id,
                "segment_index": seg["segment_index"],
                "from_node": seg["from_node"],
                "to_node": seg["to_node"],
                "walking_time": seg["walking"],
                "stair_time": seg["stair"],
                "base_service_time": seg["base_service"],
                "victim_service_time": seg["victim_service"],
                "segment_total_time": seg["segment_total"],
                "cum_time_end": seg["cum_time_end"],
                "is_exit_leg": is_exit_label(config, seg["to_node"]),
            })


# --------------------------
# APPLY TO BUILDING 3 (F1/F2, LEFT & RIGHT) WITH AHP FIXED ROUTES
# --------------------------
if __name__ == "__main__":
    # 1) Load your floor configurations from YAML
    B3_F1_L = load_single_config("B3F1_Left.yaml",  name="B3_Floor1_Left")
    B3_F1_R = load_single_config("B3F1_Right.yaml", name="B3_Floor1_Right")
    B3_F2_L = load_single_config("B3F2_Left.yaml",  name="B3_Floor2_Left")
    B3_F2_R = load_single_config("B3F2_Right.yaml", name="B3_Floor2_Right")

    # 2) AHP-derived fixed routes for Building 3
    # NOTE: the room labels below must match the labels in your YAML exactly.

    # ---------- Building 3, Floor 1, LEFT wing ----------
    B3F1_L_routes = {
        0: ["LowerContainer", "Library2", "BackstageWashroom"],
        1: ["Auditorium", "LibraryOffice", "Washroom"],
        2: ["Stage", "StorageL1"],
        3: ["Backstage", "StorageL2", "Library1", "KTStorage"],
    }
    kids_B3F1_L: Dict[str, int] = {}

    # ---------- Building 3, Floor 1, RIGHT wing ----------
    B3F1_R_routes = {
        0: ["DayRoom", "Bath1", "BioLab", "Corridor1"],
        1: ["Room1", "Bath2", "ESSLab", "Corridor2"],
        2: ["Room2", "ESSOffice", "Corridor3"],
        3: ["Room3", "ChemLab", "ESSStorage"],
        4: ["Room4", "PhysicsLab", "ChemStorage"],
    }
    kids_B3F1_R: Dict[str, int] = {}

    # ---------- Building 3, Floor 2, LEFT wing ----------
    B3F2_L_routes = {
        0: ["Container", "StorageK"],
        1: ["Kitchen", "Washroom"],
        2: ["Corridor"],
    }
    kids_B3F2_L: Dict[str, int] = {}

    # ---------- Building 3, Floor 2, RIGHT wing ----------
    B3F2_R_routes = {
        0: ["Room1", "Room2", "Bath2"],
        1: ["Bath1", "Room3", "Room4"],
    }
    kids_B3F2_R: Dict[str, int] = {}

    # Assume clear smoke for this Building 3 scenario
    smoke_level = "clear"

    # 3) Collect results for all floors/wings
    results_rows: List[Dict[str, Any]] = []
    time_log_rows: List[Dict[str, Any]] = []

    # ---- B3 Floor 1 LEFT ----
    run_scenario(
        config=B3_F1_L,
        scenario_description="B3F1_Left | AHP fixed routes",
        num_responders=4,
        kids_per_room=kids_B3F1_L,
        smoke_level=smoke_level,
        results_rows=results_rows,
        time_log_rows=time_log_rows,
        verbose=True,
        fixed_route_plan=B3F1_L_routes,
    )

    # ---- B3 Floor 1 RIGHT ----
    run_scenario(
        config=B3_F1_R,
        scenario_description="B3F1_Right | AHP fixed routes",
        num_responders=5,
        kids_per_room=kids_B3F1_R,
        smoke_level=smoke_level,
        results_rows=results_rows,
        time_log_rows=time_log_rows,
        verbose=True,
        fixed_route_plan=B3F1_R_routes,
    )

    # ---- B3 Floor 2 LEFT ----
    run_scenario(
        config=B3_F2_L,
        scenario_description="B3F2_Left | AHP fixed routes",
        num_responders=3,
        kids_per_room=kids_B3F2_L,
        smoke_level=smoke_level,
        results_rows=results_rows,
        time_log_rows=time_log_rows,
        verbose=True,
        fixed_route_plan=B3F2_L_routes,
    )

    # ---- B3 Floor 2 RIGHT ----
    run_scenario(
        config=B3_F2_R,
        scenario_description="B3F2_Right | AHP fixed routes",
        num_responders=2,
        kids_per_room=kids_B3F2_R,
        smoke_level=smoke_level,
        results_rows=results_rows,
        time_log_rows=time_log_rows,
        verbose=True,
        fixed_route_plan=B3F2_R_routes,
    )

    # 4) Total Building 3 sweep time (treat floors/wings sequential)
    building_total = sum(r["total_time_sec"] for r in results_rows)
    print(f"\n=== Building 3 total sweep time (sequential floors/wings) = {building_total:.1f}s ===")

    # 5) Write results to Excel with date in filename
    today_str = datetime.now().strftime("%Y%m%d")
    results_filename = f"evac_B3_mTSP__noVic_Clear_summary_{today_str}.xlsx"
    time_log_filename = f"evac_B3_mTSP__noVic_Clear_timesplit_{today_str}.xlsx"

    df_summary = pd.DataFrame(results_rows)
    df_time = pd.DataFrame(time_log_rows)

    df_summary.to_excel(results_filename, index=False)
    df_time.to_excel(time_log_filename, index=False)

    print(f"\nSummary results written to: {results_filename}")
    print(f"Time-split log written to: {time_log_filename}")
    print("Program has been successfully run.")
