import os
import pandas as pd
from datetime import datetime

from floor_config import load_floor_configs_from_yaml
from engine3_evacuation import run_scenario    # your existing solver + wrapper


# -------------------------------
# PARAMETERS FOR ALL SCENARIOS
# -------------------------------
RESPONDER_OPTIONS = [1, 2, 3, 4, 5, 6]
#SMOKE_OPTIONS = ["clear", "heavy"]
SMOKE_OPTIONS = ["clear"]
KIDS_SCENARIOS = [
    ("kids0_none", {}),
    # ("kids1_room1", {"Room1": 1}),                     # generic example; per floor you can redefine
    # ("kids2_room1_room2", {"Room1": 1, "Room2": 1}),
]


# -------------------------------
# AUTO-LOAD ALL FLOOR CONFIGS
# -------------------------------
def load_all_configs(config_dir="configs"):
    configs = []
    for filename in os.listdir(config_dir):
        if filename.endswith(".yaml"):
            yaml_path = os.path.join(config_dir, filename)
            floor_list = load_floor_configs_from_yaml(yaml_path)
            configs.extend(floor_list)
    return configs


# -------------------------------
# RUN ALL SCENARIOS ON ALL FLOORS
# -------------------------------
def run_all():
    configs = load_all_configs("configs")
    print(f"Loaded {len(configs)} floor configurations.")

    results_rows = []

    for cfg in configs:
        print(f"\n=== Running scenarios for {cfg.name} ===")

        # Generate victim scenarios **specific to this floor's rooms**
        kids_scenarios = [
            ("kids0_none", {}),
        #     ("kids1_room1", {cfg.rooms[0]: 1}) if len(cfg.rooms) >= 1 else ("kids1_none", {}),
        #     ("kids2_first_two", {cfg.rooms[0]: 1, cfg.rooms[1]: 1}) if len(cfg.rooms) >= 2 else ("kids2_none", {}),
         ]

        for num_resp in RESPONDER_OPTIONS:
            for smoke in SMOKE_OPTIONS:
                for kids_label, kids_dict in kids_scenarios:
                    scenario_desc = (
                        f"{cfg.name} | responders={num_resp} | smoke={smoke} | {kids_label}"
                    )

                    run_scenario(
                        config=cfg,
                        scenario_description=scenario_desc,
                        num_responders=num_resp,
                        kids_per_room=kids_dict,
                        smoke_level=smoke,
                        results_rows=results_rows,
                        verbose=False,
                    )

    # -------------------------------
    # EXPORT COMBINED RESULTS TO EXCEL
    # -------------------------------
    today_str = datetime.now().strftime("%Y%m%d")
    filename = f"Evac_AllFloors_{today_str}.xlsx"

    df = pd.DataFrame(results_rows)
    df.to_excel(filename, index=False)

    print(f"\nAll results written to: {filename}")
    print("Program has been successfully run!")


# -------------------------------
# RUN WHEN EXECUTED
# -------------------------------
if __name__ == "__main__":
    run_all()
