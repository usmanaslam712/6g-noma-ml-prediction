"""
Run every notebook, scenario by scenario, in order

- Uses papermill: it runs a notebook from start to end and saves it with its outputs
- Order matters inside a scenario: the model notebooks save their best settings,
  then stacking and the final comparison read them
- Only scenarios that already have notebooks are run
- Usage: python run_all.py            (all scenarios)
         python run_all.py main       (one scenario)
"""
import sys
from pathlib import Path

import papermill as pm

ROOT = Path(__file__).resolve().parent
SCENARIOS = ["main", "hybrid", "realtime_bus"]

# pick the scenarios from the command line, or run all of them
chosen = sys.argv[1:] or SCENARIOS
for scenario in chosen:
    scenario_dir = ROOT / "main" if scenario == "main" else ROOT / "scenarios" / scenario
    nb_dir = scenario_dir / "notebooks"
    # notebooks are numbered 01_, 02_, ..., so sorting gives the run order; archive/ is skipped
    notebooks = sorted(nb_dir.glob("[0-9][0-9]_*.ipynb"))
    if not notebooks:
        print(f"{scenario}: no notebooks yet, skipped")
        continue
    for nb in notebooks:
        print(f"{scenario}: running {nb.name}")
        # run from the notebook's own folder; each notebook sets its own SCENARIO in its first cell
        pm.execute_notebook(str(nb), str(nb), cwd=str(nb_dir), kernel_name="python3")
print("done")
