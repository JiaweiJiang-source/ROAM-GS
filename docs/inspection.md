# O300 inspection and held-out surface evaluation

The planner checks surface quality before departure and estimates repeated travel to repair goals. Planning uses only observations collected so far. Reference coverage, room boundaries and evaluation views remain offline.

## Collect and replay

Replace `<id>` with the filename stem of an HSSD or HM3D [registration](../configs/scenes/). The example compares two trials from the same pose with different seeds. To evaluate an existing pair, set `OLD` and `NEW` to their run directories and skip collection.

```bash
ID="<id>"
OLD="runs/$ID-seed46"
NEW="runs/$ID-seed23"
RESULTS="results/$ID-inspection"

python run.py --scene "$ID" --seed 46 --output "$OLD"
bash scripts/o300.sh "$ID" "$NEW"
python evaluation/trajectory.py --run "$NEW" --views 100 150 200 300 \
    --output "$RESULTS/trajectory.json" --save-path "$RESULTS/path.npz"
python evaluation/replay.py --run "$NEW" --compare "$OLD" --views 300 \
    --labels "Seed 46" "Seed 23" --seconds 24 --hold 3 --output "$RESULTS/compare.mp4"
```

## Surface repair

* The planner tests the current location, nearby safe points on either side of the target and small height changes. The usual visibility, pitch and route checks still apply.
* An endpoint is considered familiar within 0.4 m and 30° of a capture in the previous 40, or within 0.22 m and 20° of any previous capture. Distinct views are preferred before applying the goal lock. If every checked choice is familiar, the planner can still use a checked fallback. Turning in place to see a different surface remains possible.
* The planner considers full route lengths, recent trajectory overlap and alignment with the direction of recent travel. It lowers the extra cost near openings and exempts travel on a committed mission. Motion costs are soft. Reducing returns too aggressively can delay exploration of a distant room.
* The mapper spawns surfels when the mean squared RGB error exceeds 0.055. Depth and opacity can also trigger insertion. The RGB coefficient learning rate is 0.001. Each batch includes two recent frames and up to four weighted older frames. New missions get extra credit for supporting multiple surface cells in the actual endpoint view and revealing space beyond the current prefix. Every capture still receives ten Adam updates. Check `CONFIG.json` for the resolved mapper. Both runs use these settings.
* `TIMELINE.json` pairs each actual post-update `repair_feedback` event with a decision in `uav_decisions/`. An observation attempt requires projected support in the target. The online improvement flag uses a mean residual reduction of at least 0.01 or a missing fraction reduction of at least 0.05. A travel step is separate.

## Measure surfaces offline

Choose a scene with a [registered evaluation split](../evaluation/splits/) and set `REF` to the matching [reference cache](data-and-evaluation.md).

```bash
REF="/path/to/$ID/eval1600positions"
python evaluation/checkpoint.py --run "$NEW" --views 300 --reference-root "$REF" \
    --test-views "evaluation/splits/$ID.json" --output "$RESULTS/O0300"
python evaluation/repair_quality.py --run "$NEW" --compare "$OLD" \
    --test-views "evaluation/splits/$ID.json" --reference-root "$REF" \
    --first 150 --last 300 --samples 384 --stride 2 --seed 23 --output "$RESULTS/patches"
```

The second command needs registered cached RGB-D views with normalized intrinsics. It collects the union of one-metre target cells seen in captures 151–300 with at least 1,024 supporting pixels per attempt, including attempts with no measured gain. It samples 384 registered cameras without replacement and backprojects reference depth in [0.1, 5] m at every second row and column. The same pixel centres and target cells are used for all three predictions. Predictions do not control the mask.

`quality.json` gives pooled RGB PSNR on these pixels, plus the fraction with predicted opacity at least 0.5 and depth within 5 cm. The latter is a camera-space diagnostic. The paper's Cov5 and Cov10 are mesh-based measures reported by `checkpoint.py`. The sampled target diagnostic depends on the run that selected those cells. Compare models under a common mask and report the full registered evaluation too. Later gains include additional views and optimization, so they cannot isolate the effect of one repair.

## Room inspection

The controller uses a local neighbourhood as a proxy for a room. It has no floor plan or room labels. Target proposals include horizontal views near the starting camera height on connected free space. Each proposal must pass the same visibility, pitch, path and endpoint checks.

* Sample at most 1,280 surface cells within 3.8 m. Each checked endpoint projects visible cells onto 64 image tiles. Each tile retains the largest contribution. Residual error, missing opacity support and a single previous viewing direction contribute to the inspection score. The unresolved component uses cells seen within the last 18 steps. The wider-view component can also use older cells.
* A route of at least 1.55 m or a goal displacement of at least 1.40 m triggers a departure check. An alternative must have a checked route of at most 1.05 m, weighted visible support of at least 0.24 and unresolved support of at least 0.06. A difference of at least 0.035 in unresolved support earns a bounded extra preference. Committed missions skip the adjustment. The departure preference is disabled for six decisions after a hold and when the proposed goal or endpoint reveals a promising opening.
* The source of a hold is recorded in `uav_decisions/NNNN.json` under `room_check`. `initial` is the highest-scoring eligible index before local scoring, `proposed` is the leader after local scoring and `held` indicates a final change from that leader to a nearby view. These indices refer to this decision's candidate list. The current view is already captured when a decision is made, so decision 0001 selects capture 2.
* A recorded change to a selected index describes one decision. An early choice can change all subsequent observations. Include whole-scene results and movement costs when comparing policies.

### Accounting for the whole repair approach

The planner adjusts the score of each approach to a repair target. It considers the complete checked route even when the agent will take a picture earlier. It discounts a predicted opening and preserves committed travel. No return segment is appended. `room_check.route` records the highest-scoring eligible index before and after this adjustment and the two costs. When the field is absent no adjustment was evaluated. The field `initial` is the leading index *after* the route adjustment.

### Matched cameras and targets

Both runs need O150 and O300 checkpoints. Choose camera IDs from the matching evaluation split before inspecting predictions.

```bash
SPLIT="evaluation/splits/$ID.json"
IDS=$(python -c 'import json,sys; print(*(v["original_index"] for v in json.load(open(sys.argv[1]))["views"][:3]))' "$SPLIT")

python evaluation/room_replay.py --run "$NEW" --compare "$OLD" --test-views "$SPLIT" \
    --indices $IDS --views 300 --output "$RESULTS/indoor.mp4"

python evaluation/repair_quality.py --run "$NEW" --compare "$OLD" --test-views "$SPLIT" \
    --reference-root "$REF" --targets-from compare --output "$RESULTS/fixed"
```

The video uses native Gaussian rendering with matched camera positions and yaw offsets. The left panel shows `--compare` and the right shows `--run`. Only the central view has the registered orientation. The two maps stay fixed. The default is a ±22° sweep in 4.5 seconds per position. The JSON manifest records the camera IDs, angles and model hashes.

`--targets-from compare` fixes the target mask to the previous run. Use `--targets-from run` with a separate output folder to measure the newer run's targets as well. The labels `earlier`, `previous` and `current` always denote the new run at O150, the previous run at O300 and the new run at O300 with the default checkpoints.

## 中文速查

把 `<id>` 替换成场景配置的文件名，去掉 `.json` 后缀。第一组命令对比同一场景的两次采集。离线补扫评估需要参考缓存，建议同时检查留出视角下的目标区域、全场结果和实际路程。
