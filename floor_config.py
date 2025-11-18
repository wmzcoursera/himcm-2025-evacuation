from dataclasses import dataclass
from typing import Dict, List, Tuple
from pathlib import Path
import yaml


@dataclass
class FloorConfig:
    """Configuration for a single floor or wing.

    Fields match the YAML structure:

    - name: unique name for this floor/wing (e.g., "B2_Floor1")
    - depot_label: label of the starting node (e.g., main stair on that floor)
    - outside_label: virtual outside node used as the end of each route
    - rooms: list of room labels that should be serviced
    - coords: mapping from label -> [x, y] (in metres)
              must include depot_label, outside_label, and any exits
    - exit_points: list of [x, y] coordinates for all exits on this floor
    - room_types: mapping from room label -> type string
                  (e.g., "office", "daycare", "storage", "washroom", ...)
    """
    name: str
    depot_label: str
    outside_label: str
    rooms: List[str]
    coords: Dict[str, Tuple[float, float]]
    exit_points: List[Tuple[float, float]]
    room_types: Dict[str, str]


def _as_tuple_list(seq):
    """Convert a list of [x, y] into a list of (x, y) tuples."""
    return [tuple(p) for p in seq]


def _as_coord_dict(d):
    """Convert {label: [x, y]} into {label: (x, y)} with float values."""
    return {k: (float(v[0]), float(v[1])) for k, v in d.items()}


def load_floor_configs_from_yaml(yaml_path: str) -> List[FloorConfig]:
    """Load one or more FloorConfig objects from a YAML file.

    YAML structure should be a list of floor configs, for example:

    - name: B2_Floor1
      depot_label: Staircase1
      outside_label: OutsideB2_F1
      rooms:
        - NapRoom
        - Washroom
      coords:
        Staircase1: [0, 0]
        NapRoom: [-7, -5]
        OutsideB2_F1: [0, 0]
      exit_points:
        - [0, 0]
      room_types:
        NapRoom: daycare
        Washroom: washroom
    """
    path = Path(yaml_path)
    if not path.exists():
        raise FileNotFoundError(f"YAML file not found: {yaml_path}")

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, list):
        raise ValueError("YAML root must be a list of floor configurations.")

    configs: List[FloorConfig] = []
    for item in data:
        cfg = FloorConfig(
            name=item["name"],
            depot_label=item["depot_label"],
            outside_label=item["outside_label"],
            rooms=list(item["rooms"]),
            coords=_as_coord_dict(item["coords"]),
            exit_points=_as_tuple_list(item["exit_points"]),
            room_types=dict(item["room_types"]),
        )
        configs.append(cfg)
    return configs


def load_single_config(yaml_path: str, name: str | None = None) -> FloorConfig:
    """Convenience helper to load exactly one FloorConfig from YAML.

    If 'name' is None:
        - the YAML file must contain exactly one config, which is returned.

    If 'name' is provided:
        - the YAML file may contain multiple configs;
        - the one whose 'name' field matches is returned.

    Raises ValueError/KeyError if not found or ambiguous.
    """
    configs = load_floor_configs_from_yaml(yaml_path)

    if name is None:
        if len(configs) != 1:
            raise ValueError(
                f"Expected exactly 1 config in {yaml_path}, "
                f"found {len(configs)}. Pass 'name=' to select one."
            )
        return configs[0]

    for cfg in configs:
        if cfg.name == name:
            return cfg

    raise KeyError(f"No floor config with name='{name}' in {yaml_path}.")
