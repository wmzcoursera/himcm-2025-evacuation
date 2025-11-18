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
# We model corridor smoke with dS/dt = alpha - beta S, S(0)=0.
# Solution: S(t) = (alpha/beta) * (1 - exp(-beta t))
# Speed is reduced as v(t) = v0 * exp(-k S(t)).
# For TSP, we compress to a single slowdown factor over [0, T_end]:
#  S̄ ≈ S(T_end/2), v_eff = v0 * exp(-k S̄), time_factor = v0 / v_eff.

# Rough sweep horizon in seconds for one floor (you can tune this)
ODE_T_END_EST = 180.0  # seconds


def smoke_S_of_t(t: float, alpha: float, beta: float) -> float:
    """Smoke level S(t) for dS/dt = alpha - beta*S, S(0)=0."""
    if beta <= 0.0:
        # No clearance; simple linear growth as a fallback.
        return alpha * t
    return (alpha / beta) * (1.0 - math.exp(-beta * t))


def smoke_params_from_level(smoke_level: str):
    """
    Map qualitative smoke level to (alpha, beta, k) for ODE model.
    You can calibrate these three sets to match your paper's 'clear/moderate/heavy'.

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

    - Between real nodes: (Manhattan distance / WALK_SPEED) * move_factor.
    - To OUTSIDE: distance from 'a' to nearest exit + stair traversal (both scaled).
    - From OUTSIDE: 0 (end node only).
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


# --------------------------
# HELPERS TO SUMMARIZE ROUTES / VICTIMS
# --------------------------
def summarize_routes(routes: List[Dict[str, Any]]) -> str:
    """
    Turn per-vehicle route info into a compact text summary.
    Example: "R0: Stair -> Room1 -> Outside | R1: Stair -> Room2 -> Outside"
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
# CORE SOLVER
# --------------------------
def solve_floor_sweep(
    config: FloorConfig,
    num_responders: int,
    kids_per_room: Dict[str, int],
    smoke_level: str = "clear",
    verbose: bool = True,
):
    """
    Returns:
        (makespan, routes)

    - makespan: int seconds if feasible, or None if infeasible.
    - routes: list of dicts per responder:
        {
          "vehicle_id": v,
          "nodes": [...],
          "times": [...],
          "segments": [  # per-leg detail for time split
              {
                "segment_index": k,
                "from_node": ...,
                "to_node": ...,
                "walking": ...,
                "stair": ...,
                "base_service": ...,
                "victim_service": ...,
                "segment_total": ...,
                "cum_time_end": ...
              },
              ...
          ],
          "walk_time": ...,
          "stair_time": ...,
          "base_service_time": ...,
          "victim_service_time": ...
        }
      or [] if infeasible.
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

    # --- compute ODE-based slowdown factor for movement ---
    move_time_factor = movement_slowdown_factor(smoke_level, ODE_T_END_EST)

    node_labels = [config.depot_label] + config.rooms + [config.outside_label]
    n_nodes = len(node_labels)

    # Build cost matrix with ODE slowdown (for completeness/debugging)
    cost_matrix = build_cost_matrix(config, node_labels, kids_per_room, move_time_factor)

    # Service times (base + victim), with discrete smoke factor for victims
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

    # To store per-arc component breakdown
    component_log: Dict[tuple, Dict[str, float]] = {}

    def time_callback(from_index, to_index):
        """
        Transit callback combining:
          - ODE-adjusted walking + stair time (movement)
          - base + victim service at destination
        """
        i = manager.IndexToNode(from_index)
        j = manager.IndexToNode(to_index)
        a_label = node_labels[i]
        b_label = node_labels[j]

        # ---- Walking & stair time (baseline) ----
        if a_label == config.outside_label:
            walking_time = 0.0
            stair_time = 0.0
        elif b_label == config.outside_label:
            # corridor + stair
            pa = config.coords[a_label]
            d_min = min(manhattan(pa, e) for e in config.exit_points)
            walking_time = d_min / WALK_SPEED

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

        k_victims = kids_per_room.get(b_label, 0)
        # victim part based on our discrete smoke factor (clear/moderate/heavy)
        # used earlier when building service_map:
        victim_service = service_total - base_service

        segment_total = walking_time + stair_time + service_total

        component_log[(a_label, b_label)] = {
            "walking": walking_time,
            "stair": stair_time,
            "base_service": base_service,
            "victim_service": victim_service,
            "segment_total": segment_total,
        }

        return int(round(segment_total))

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

    # --- "Must go directly to OUTSIDE after victim room" constraint ---
    end_indices = {routing.End(v) for v in range(num_vehicles)}
    victim_rooms = [r for r, k in kids_per_room.items() if k > 0]

    for r in victim_rooms:
        if r not in config.rooms:
            continue
        room_node_id = node_labels.index(r)
        room_index = manager.NodeToIndex(room_node_id)
        next_var = routing.NextVar(room_index)
        # Only allow "next" to be an End index
        for idx in range(routing.Size()):
            if idx not in end_indices:
                next_var.RemoveValue(idx)
    # -----------------------------------------------------------------

    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_params.time_limit.FromSeconds(10)

    solution = routing.SolveWithParameters(search_params)

    # If OR-Tools cannot find a solution, treat as infeasible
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

        # Build per-segment component list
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
):
    """
    Wrapper around solve_floor_sweep():
      - runs the solver
      - captures makespan + routes
      - appends a summary row into results_rows for Excel
      - appends detailed time-split rows per segment into time_log_rows
    """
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
                "is_exit_leg": (seg["to_node"] == config.outside_label),
            })


# --------------------------
# SENSITIVITY ANALYSIS HELPERS
# --------------------------
def run_engine_once_for_sensitivity(
    config: FloorConfig,
    kids_per_room: Dict[str, int],
    smoke_level: str,
    num_responders: int,
) -> Any:
    """
    Run a single scenario (one floor) and return makespan (or None if infeasible).
    Used by the sensitivity analysis.
    """
    makespan, _ = solve_floor_sweep(
        config=config,
        num_responders=num_responders,
        kids_per_room=kids_per_room,
        smoke_level=smoke_level,
        verbose=False,
    )
    return makespan


def run_sensitivity_analysis(
    config: FloorConfig,
    kids_per_room: Dict[str, int],
    smoke_level: str,
    baseline_responders: int,
):
    """
    One-way sensitivity analysis on:
      - WALK_SPEED
      - BASE_VICTIM_TIME
      - STAIR_CLEAR_TIME
      - STAIR_VICTIM_FACTOR
    plus discrete sensitivity on number of responders (1..6).

    Results are written to an Excel file with three sheets:
      - param_sensitivity
      - responders
      - summary
    """
    global WALK_SPEED, BASE_VICTIM_TIME, STAIR_CLEAR_TIME, STAIR_VICTIM_FACTOR

    # Store baseline parameter values
    baseline_values = {
        "WALK_SPEED": WALK_SPEED,
        "BASE_VICTIM_TIME": BASE_VICTIM_TIME,
        "STAIR_CLEAR_TIME": STAIR_CLEAR_TIME,
        "STAIR_VICTIM_FACTOR": STAIR_VICTIM_FACTOR,
    }

    # Baseline run (baseline physical parameters + baseline responder count)
    base_makespan = run_engine_once_for_sensitivity(
        config=config,
        kids_per_room=kids_per_room,
        smoke_level=smoke_level,
        num_responders=baseline_responders,
    )

    print(f"\n[SA] Baseline makespan for {config.name} "
          f"(N={baseline_responders}, smoke={smoke_level}): {base_makespan}s")

    # One-way parameter sensitivity
    factors = [0.5, 0.9, 1.1, 1.5]
    param_rows: List[Dict[str, Any]] = []

    for param_name in ["WALK_SPEED", "BASE_VICTIM_TIME",
                       "STAIR_CLEAR_TIME", "STAIR_VICTIM_FACTOR"]:
        base_val = baseline_values[param_name]

        for f in factors:
            new_val = base_val * f

            # Temporarily override the global parameter
            if param_name == "WALK_SPEED":
                WALK_SPEED = new_val
            elif param_name == "BASE_VICTIM_TIME":
                BASE_VICTIM_TIME = new_val
            elif param_name == "STAIR_CLEAR_TIME":
                STAIR_CLEAR_TIME = new_val
            elif param_name == "STAIR_VICTIM_FACTOR":
                STAIR_VICTIM_FACTOR = new_val

            makespan = run_engine_once_for_sensitivity(
                config=config,
                kids_per_room=kids_per_room,
                smoke_level=smoke_level,
                num_responders=baseline_responders,
            )

            if base_makespan is not None and makespan is not None:
                delta_pct = 100.0 * (makespan - base_makespan) / base_makespan
            else:
                delta_pct = None

            param_rows.append({
                "parameter": param_name,
                "baseline_value": base_val,
                "factor": f,
                "new_value": new_val,
                "baseline_makespan_s": base_makespan,
                "makespan_s": makespan,
                "delta_percent": delta_pct,
                "floor_name": config.name,
                "smoke_level": smoke_level,
                "num_responders": baseline_responders,
            })

        # Restore that parameter to baseline
        WALK_SPEED = baseline_values["WALK_SPEED"]
        BASE_VICTIM_TIME = baseline_values["BASE_VICTIM_TIME"]
        STAIR_CLEAR_TIME = baseline_values["STAIR_CLEAR_TIME"]
        STAIR_VICTIM_FACTOR = baseline_values["STAIR_VICTIM_FACTOR"]

    param_df = pd.DataFrame(param_rows)

    # Summary (max |ΔT|% per parameter)
    if not param_df.empty:
        summary_df = (
            param_df.groupby("parameter")["delta_percent"]
            .apply(lambda col: col.abs().max())
            .reset_index(name="max_abs_delta_percent")
            .sort_values("max_abs_delta_percent", ascending=False)
        )
    else:
        summary_df = pd.DataFrame(columns=["parameter", "max_abs_delta_percent"])

    # Responder sensitivity
    resp_rows: List[Dict[str, Any]] = []
    resp_range = range(1, 7)

    for n in resp_range:
        makespan_n = run_engine_once_for_sensitivity(
            config=config,
            kids_per_room=kids_per_room,
            smoke_level=smoke_level,
            num_responders=n,
        )
        if base_makespan is not None and makespan_n is not None:
            delta_pct_n = 100.0 * (makespan_n - base_makespan) / base_makespan
        else:
            delta_pct_n = None

        resp_rows.append({
            "NUM_RESPONDERS": n,
            "makespan_s": makespan_n,
            "delta_percent_vs_baseline": delta_pct_n,
            "floor_name": config.name,
            "smoke_level": smoke_level,
            "baseline_NUM_RESPONDERS": baseline_responders,
        })

    resp_df = pd.DataFrame(resp_rows)

    # Marginal improvement when adding one more responder
    if not resp_df.empty:
        resp_df = resp_df.sort_values("NUM_RESPONDERS")
        resp_df["improvement_vs_prev_s"] = resp_df["makespan_s"].diff(-1) * -1

    # Write to Excel
    today_str = datetime.now().strftime("%Y%m%d")
    filename = f"evac_sensitivity_{config.name}_B2F1_{today_str}.xlsx"

    with pd.ExcelWriter(filename) as writer:
        param_df.to_excel(writer, sheet_name="param_sensitivity", index=False)
        resp_df.to_excel(writer, sheet_name="responders", index=False)
        summary_df.to_excel(writer, sheet_name="summary", index=False)

    print(f"[SA] Sensitivity analysis written to: {filename}")


# --------------------------
# BUILDING-LEVEL SMOKE SCENARIOS (B2 + B3) WITH VICTIMS
# --------------------------
if __name__ == "__main__":
    # 1) Load your floor configurations from YAML
    # --- Building 2: Floors 1–3 ---
    B2_F1 = load_single_config("B2F1.yaml", name="B2_Floor1")
    B2_F2 = load_single_config("B2F2.yaml", name="B2_Floor2")
    B2_F3 = load_single_config("B2F3.yaml", name="B2_Floor3")

    # --- Building 3: Floor 1/2, Left/Right wings ---
    B3_F1_L = load_single_config("B3F1_Left.yaml",  name="B3_Floor1_Left")
    B3_F1_R = load_single_config("B3F1_Right.yaml", name="B3_Floor1_Right")
    B3_F2_L = load_single_config("B3F2_Left.yaml",  name="B3_Floor2_Left")
    B3_F2_R = load_single_config("B3F2_Right.yaml", name="B3_Floor2_Right")

    # 2) Assumptions for this illustration
    responders_B2 = 3
    responders_B3 = 3

    # --- Kids / victim distributions ---
    # Building 2, Floor 1: 1 kid in Nap, 1 kid in Play
    # ⚠ Make sure "NapRoom" and "Playroom" match the exact room labels in B2F1.yaml
    kids_B2_F1: Dict[str, int] = {
        "NapRoom": 1,
        "Playroom": 1,
    }

    # Building 2, Floor 2 & 3: no kids
    kids_none: Dict[str, int] = {}

    # Building 3, Floor 2 Left: 1 kid in kitchen storage
    # ⚠ Replace "StorageK" with the exact room label in your B3F2_Left.yaml
    kids_B3_F2_L: Dict[str, int] = {
        "StorageK": 1,
    }

    # Other B3 floors: no kids
    kids_B3_F1_L: Dict[str, int] = {}
    kids_B3_F1_R: Dict[str, int] = {}
    kids_B3_F2_R: Dict[str, int] = {}

    # 3) Collect all results and per-segment logs here
    results_rows: List[Dict[str, Any]] = []
    time_log_rows: List[Dict[str, Any]] = []

    # ------------------------------
    # Scenario A: Building 2
    # ------------------------------
    b2_floors = [
        # (config, human-readable label, smoke_level, kids_dict, kids_label)
        (B2_F1, "B2 Floor 1 Daycare fire",     "heavy",    kids_B2_F1, "kids2_nap1_play1"),
        (B2_F2, "B2 Floor 2 above daycare",    "moderate", kids_none,  "kids0_none"),
        (B2_F3, "B2 Floor 3 upper floor",      "clear",    kids_none,  "kids0_none"),
    ]

    for cfg, label, smoke_level, kids_dict_floor, kids_label in b2_floors:
        scenario_desc = (
            f"{label} | responders={responders_B2} "
            f"| smoke={smoke_level} | {kids_label}"
        )
        run_scenario(
            config=cfg,
            scenario_description=scenario_desc,
            num_responders=responders_B2,
            kids_per_room=kids_dict_floor,
            smoke_level=smoke_level,
            results_rows=results_rows,
            time_log_rows=time_log_rows,
            verbose=False,  # set True to print detailed routes
        )

    # ------------------------------
    # Scenario B: Building 3
    # ------------------------------
    b3_floors = [
        (B3_F2_L, "B3 Floor 2 Left kitchen fire",   "heavy",    kids_B3_F2_L, "kids1_kitchen_storage"),
        (B3_F1_L, "B3 Floor 1 Left under kitchen",  "moderate", kids_B3_F1_L, "kids0_none"),
        (B3_F1_R, "B3 Floor 1 Right wing",          "clear",    kids_B3_F1_R, "kids0_none"),
        (B3_F2_R, "B3 Floor 2 Right wing",          "clear",    kids_B3_F2_R, "kids0_none"),
    ]

    for cfg, label, smoke_level, kids_dict_floor, kids_label in b3_floors:
        scenario_desc = (
            f"{label} | responders={responders_B3} "
            f"| smoke={smoke_level} | {kids_label}"
        )
        run_scenario(
            config=cfg,
            scenario_description=scenario_desc,
            num_responders=responders_B3,
            kids_per_room=kids_dict_floor,
            smoke_level=smoke_level,
            results_rows=results_rows,
            time_log_rows=time_log_rows,
            verbose=False,
        )

    # 4) Write combined scenario results (like before)
    today_str = datetime.now().strftime("%Y%m%d")
    results_filename = f"evac_B2_B3_smoke_scenarios_{today_str}.xlsx"
    time_log_filename = f"evac_B2_B3_timesplit_{today_str}.xlsx"

    df_summary = pd.DataFrame(results_rows)
    df_time = pd.DataFrame(time_log_rows)

    df_summary.to_excel(results_filename, index=False)
    df_time.to_excel(time_log_filename, index=False)

    print(f"\nSummary results written to: {results_filename}")
    print(f"Time-split log written to: {time_log_filename}")

    # 5) Run sensitivity analysis on a representative scenario:
    #    Building 2 Floor 1, heavy smoke, 2 kids, baseline 3 responders
    run_sensitivity_analysis(
        config=B2_F1,
        kids_per_room=kids_B2_F1,
        smoke_level="heavy",
        baseline_responders=responders_B2,
    )

    print("Program has been successfully run (scenarios + sensitivity).")
