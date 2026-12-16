# Experiment protocols

[Return to the quick start](../README.md) · [Export coverage videos](coverage.md)

Set `--views N` to choose a capture budget on any dataset. HSSD and HM3D use ten optimizer updates per capture. An O300 run saves a map every 25 captures. For O100, O300 and O500, collect 500 views in one run. The optimizer hook counts 1,000, 3,000 and 5,000 completed updates at these checkpoints. Sensor settings follow §4.1 of the paper, with a 60° × 60° field of view, depth in [0.1, 5] m, fixed roll and a single capture pitch of −60°, 0° or 60°. Virtual poses on a route do not request RGB-D.

The launcher reads the initial pose from `configs/scenes/<id>.json`. The default seed is 23. Change it with `--seed` to run another trial from the same pose. Replica defaults to the 80 or 200 captures specified by `registered_views`. The paper's Table 1 aggregates homes and multiple seeds.

## Running a continuous sequence

Choose an HSSD or HM3D registration and replace `<id>` with its filename stem. Use a new output directory each time.

```bash
ID="<id>"
RUN="runs/$ID-o500"
python run.py --scene "$ID" --output "$RUN" --views 500 --checkpoints 100 300 500
```

GPU reductions can introduce small differences that affect later online decisions. See [planner details and measurement conventions](planner.md).

### Research experiments

[The experiment script](../tools/run_experiment.py) supports the seven paper ablations and historical 20-update experiments. Keep those runs separate from the standard results. The old `table1-20` spelling selects `legacy20`, including its historical depth filter and seed.

```bash
python tools/run_experiment.py --scene "$ID" --variant no_surface_memory \
  --views 500 --output "runs/$ID-no-surface-memory"
```

## Evaluate each budget

Seven registrations have [fixed 3,000-view camera lists](../evaluation/splits/). For a registered cache containing `cameras.json`, `references/` and `reference_surface.npy`, run the following after collection. Each checkpoint uses its own model and exactly the first `O` training poses for depth fusion.

```bash
REF="/path/to/$ID/eval1600positions"
for O in 100 300 500; do
  python evaluation/checkpoint.py --run "$RUN" --views "$O" \
    --test-views "evaluation/splits/$ID.json" --reference-root "$REF" \
    --output "results/$ID-o500/O$O"
done

python evaluation/trajectory.py --run "$RUN" --views 100 300 500 \
  --output "results/$ID-o500/trajectory.json" --save-path "results/$ID-o500/path.npz"
```

Read `summary.json` for PSNR, Cov10, Cov5, symmetric Chamfer distance, path length and elapsed time. The trajectory report measures repeated distance along the executed 3-D polyline. If you omit `--views` in `trajectory.py`, it reports the last saved capture count and any of O100, O300 and O500 reached by then. Both reports keep the evaluation separate from online planning. Add `--keep-mesh` to save the TSDF mesh or `--perceptual` for SSIM and LPIPS. For a closer look at retracing while coverage grows, [measure intermediate geometry and distance at matched coverage](planner.md#distance-at-matched-coverage).

### Rendering without a cache

Render the collected map at the 3,000 bundled held-out poses and compare it with RGB images rendered by Habitat from the same cameras. The default metric is PSNR. Add `--perceptual` to also compute SSIM and AlexNet LPIPS. LPIPS loads pretrained AlexNet weights on first use.

```bash
python evaluation/evaluate.py views \
  --model "$RUN/map/map_final.th" --first-observation "$RUN/observations/00000.npz" \
  --test-views "evaluation/splits/$ID.json" --habitat-config "$RUN/CONFIG.json" \
  --output "results/$ID-rgb.json"
```

To visualize the Gaussians, export the same checkpoint as a PLY. For surface coverage and Chamfer distance, use the `fuse` and `geometry` commands to evaluate a TSDF mesh against an aligned reference surface. [Evaluation commands and reference formats](data-and-evaluation.md)

```bash
python evaluation/evaluate.py ply \
  --model "$RUN/map/map_final.th" --output "results/$ID-splats.ply"
```
