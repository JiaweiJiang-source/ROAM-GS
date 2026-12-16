# Planning and cost measurements

## Capture and mapping

A run starts at its registered camera pose. Each step selects a reachable endpoint using the current occupancy grid, surface errors and viewing directions. The planner checks each traversed segment on the observed free-space grid with the configured margin. The only simulator query is at the chosen capture pose. The mapper performs ten optimizer steps for each admitted frame under `paper10`. The online planner receives pre- and post-update residuals and opacity at the captured view. The evaluation split is loaded only by the evaluator.

The run seed controls the initial pseudo-random streams. It does not guarantee identical CUDA reductions or identical subsequent closed-loop choices. A scan may return a view with zero usable depth. If weighted replay has fewer positive-weight historical frames than the requested batch, it includes all supported frames and fills the remaining slots without replacement from the zero-weight pool. Invalid weights remain errors.

## How the planner chooses views

- **Reachable endpoints.** The planner builds a graph from traversable cells and checks diagonal moves against the cells they touch. A shortcut must shorten the route, keep the endpoint fixed and pass the feasibility check. When a partial route ends on a voxel boundary, the planner prefers a nearby interior waypoint.
- **Exploration.** A grid of 12 × 12 virtual rays estimates how much new space a view can reveal. Missing depth discounts future attempts in that direction. It never makes a region traversable. Virtual samples exclude the captured endpoint.
- **Surface repair.** The planner groups nearby targets and samples complementary views of each patch. Before leaving a room it scores nearby surfaces on an 8 × 8 grid. A short inspection can take priority over a long move when it would help resolve a patch. See the [inspection thresholds](inspection.md#room-inspection).
- **Travel cost.** For eligible repair approaches of at least 0.60 m, a penalty of at most 1.1 score units accounts for overlap with the flown path, detours beyond a 0.25 m allowance and distance remaining after the next capture. A predicted opening score of at least 0.16 cancels this penalty. Committed travel is exempt.
- **Records.** Each run saves RGB-D frames, the executed path, optimizer counts and requested model snapshots. The mapper samples recent observations alongside older views.

## How to compare runs

Use the same scene, initial pose, seed, update count, test cameras and reference surface. A continuous O500 run gives three post-update checkpoints. The O100 prefix of a 500-view run can differ from a separately budgeted 100-view run when the planner uses the budget to schedule motion costs.

- `TIMELINE.json` records cumulative wall time through each completed map update and its feedback. This includes initialization and earlier I/O. Timing ends before writing that row's checkpoint. `STATUS.json` contains the overall collection time including final map export. The planner's synthetic flight time is a separate statistic. Offline rendering and surface scoring are excluded.
- `PLANNER_TIMINGS.jsonl` records inclusive timings. Calls can be nested, so summing the subcategories double-counts time.
- `evaluation/trajectory.py` independently integrates the executed XYZ path and checks every prefix against the recorded distance. To estimate repeated distance it samples arc midpoints no more than 10 cm apart and counts samples within 40 cm of a sample more than 2 m earlier along the route. This measure includes necessary returns through doorways. The pose count separately tests whether a capture was within 40 cm and 30° of a capture in the last 40 views. A change of viewing direction in place contributes no distance. The count of stationary steps is split into turns and consecutive identical poses. The latter require both translation and the Frobenius norm of the rotation matrix difference to be below 1e-5. The first such capture is reported with a one-based index.
- Checkpoint manifests include model hashes, optimizer counts and before/after random-state digests. The evaluator checks the model and frame prefix before scoring. Camera and reference hashes protect against accidental split changes.

For large reference traces, installing `msgspec==0.20.0` lets the trajectory reader skip per-candidate arrays. Without that optional dependency it uses the Python JSON parser. Both paths check the recorded movement, sensor accounting and cumulative distances.

Run `python -m unittest discover -s tests -v` in the installed environment for registration, sampler, graph, visibility, control and route checks.

## Distance at matched coverage

Save maps during a single closed-loop run. Use the same checkpoint spacing, budgets and scene registration for both runs. Set `REF` to the registered cache directory. The example writes extra snapshots for analyses of the exploration phase.

```bash
ID="<id>"
RUN="runs/$ID-dense"
SCORES="results/$ID-dense"
REF="/path/to/$ID/eval1600positions"
python run.py --scene "$ID" --output "$RUN" \
  --views 500 --checkpoints $(seq 25 25 500)
for O in $(seq 25 25 500); do
  flags=()
  case "$O" in
    100|300|500) ;;
    *) flags+=(--geometry-only) ;;
  esac
  python evaluation/checkpoint.py --run "$RUN" --views "$O" --output "$SCORES/O$O" \
    --test-views "evaluation/splits/$ID.json" --reference-root "$REF" "${flags[@]}"
done
python evaluation/trajectory.py --run "$RUN" --output "$SCORES/trajectory.json" \
  --save-path "$SCORES/path.npz"
python evaluation/growth.py --path "$SCORES/path.npz" --summaries "$SCORES"/O*/summary.json \
  --targets 80 90 95 --output "$SCORES/coverage.json"
```

For each threshold, `first_measured` reports the first evaluated checkpoint at or above it, or `null` if it was never met. Coverage may decrease. No interpolation or monotonic correction is applied. The evaluator computes Cov10 on the fused map at each checkpoint, using only the corresponding prefix of actual camera poses. The planner has no access to the reference surface or the threshold.

`reverse_m` is the subset of `repeated_m` where at least one qualifying earlier segment was traveled at an angle of 120° or more from the current direction in 3-D. Returning through a doorway may be useful. Inspect both early and later prefixes before attributing a cost to the exploration policy.

The `intervals` array reports metres of travel per observed percentage point of Cov10 gained between consecutive thresholds. The first interval starts at zero before the first capture. When a single checkpoint crosses two thresholds, the intervals are merged. Any retracing within an interval is compared against the entire path so far.
