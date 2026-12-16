# Development

The collector runs from a checkout. Start in the repository root with the [project environment](installation.md) active. New runs and exports use fresh directories so existing results stay intact.

## Where to change the code

| Path | Responsibility |
| --- | --- |
| [run.py](../run.py) | Resolve the scene registration, protocol and output directory |
| [configs/scenes/](../configs/scenes/) | Dataset-relative files, fixed starts and seeds |
| [roamgs/collector.py](../roamgs/collector.py) | Run the observation, planning and mapping loop |
| [roamgs/uav_planner.py](../roamgs/uav_planner.py) | Generate and score reachable camera poses in 3D |
| [roamgs/room.py](../roamgs/room.py), [repair.py](../roamgs/repair.py), [route_cost.py](../roamgs/route_cost.py) | Local surface checks, additional views and travel cost |
| [roamgs/variants/](../roamgs/variants/) and [replica_v2/](../roamgs/replica_v2/) | Isolated planner variants for the ablations and Replica |
| [tools/](../tools/) | Path search, goal scoring, optimization accounting and checkpoints |
| [native/ActiveGS/](../native/ActiveGS/) | Adapted Active-GS simulator, mapper, planner and configuration |
| [evaluation/](../evaluation/) | Offline rendering, coverage, held-out quality and trajectory analysis |
| [scripts/](../scripts/) | Environment setup, O300 collection and coverage video export |

## Running a scene

Replace `<id>` with the filename stem of a [scene registration](../configs/scenes/). Use `--views N` to set any positive capture budget. For HSSD and HM3D, `run.py` and `scripts/o300.sh` both default to 300 captures and seed 23. At this budget they save a trained map every 25 captures. For Replica, `run.py` uses the registered budget unless you supply `--views`. Pass `--check-data` to inspect the resolved settings without starting Habitat. A 500-view run saves O100, O300 and O500. Custom checkpoint lists always include the last capture.

The identifier `R1_UAV` appears in internal logs. For historical experiments and paper ablations, see [the experiment guide](experiments.md).

## Checks

```bash
python -m unittest discover -s tests -v
for file in scripts/*.sh; do bash -n "$file"; done
python run.py --help
```

The tests exercise scene registration, pose conventions, route geometry, inspection, replay timing and coverage measurements. They use small inputs and do not require scene downloads. A short run with a real scene additionally checks EGL, Habitat-Sim and the CUDA rasterizer.

```bash
ID="<id>"
python run.py --scene "$ID" --views 2 --output runs/smoke
```

A successful `paper10` smoke test records two accepted captures and 20 optimizer steps in `runs/smoke/STATUS.json`. To check numerical results, use the [experiment guide](experiments.md).

## Adding a scene

Copy a registration from the same dataset. Use dataset-relative asset paths and a unique scene name. Specify a valid start pose in the Z-up mapping frame, with yaw and pitch in degrees. Validate the paths with `python run.py --scene "$ID" --data-root "$DATA_ROOT" --output runs/check --check-data`. To try an unpublished registration, pass `--scene-config path/to/scene.json` in place of `--scene "$ID"`.

A scene registration defines the starting conditions. A split in [evaluation/splits/](../evaluation/splits/) fixes evaluation cameras and the hash of the matching reference surface. A new scene can use the [offline video reference](coverage.md) for exploration without registering a benchmark split.

## Sharing a checkout

Keep the dataset, generated observation logs, checkpoints, caches and exported videos outside the source tree or in ignored output directories. Run logs may contain absolute local paths. Inspect the staged files before committing and retain the [third-party notices](../THIRD_PARTY.md).
