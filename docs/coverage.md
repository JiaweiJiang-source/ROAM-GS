# Coverage videos

For the clean videos on the [project page](https://roamgs.github.io/#scenes), use [the short export command](../README.md#export-an-mp4). This guide covers the optional measurement overlay.

Start with a [recorded run](../README.md#reconstruct-a-home) that contains at least one ready checkpoint. Replace `<id>` with its registration name and set `RUN` to the saved run directory.

## One scene

```bash
ID="<id>"
RUN="runs/$ID"
bash scripts/coverage_video.sh "$RUN" "results/$ID"
```

| File in `results/<id>/` | Contents |
| --- | --- |
| `reference/reference_surface.npy` and `reference/reference.json` | Fixed offline point cloud, camera poses and reference hash, when generated locally |
| `coverage.json` | Scene, planner, seed, geometry reference, model hashes and unrounded measurements |
| `clean.mp4` and `clean.json` | Native map cutaway, trajectory and exact frame numbers |
| `replay.mp4` and `replay.json` | H.264 copy with just Cov10 and Δ in the upper right, plus its measurement metadata |

The script uses the latest ready checkpoint. Set `VIEWS` to a saved capture count to choose another endpoint. The animation shows 24 seconds of growth followed by a 3-second orbit. Longer runs automatically extend the growth phase to show every capture. `GPU_FRACTION=0.5` limits the PyTorch allocator on a shared GPU. The renderer needs the CUDA extension. Composing existing clips only needs the Python video dependencies and FFmpeg with libx264.

For a second run of the **same scene**, reuse the first reference to keep the denominator fixed. When evaluating the paper's registered views, specify the corresponding `SPLIT` as well.

```bash
REFERENCE_ROOT="results/$ID/reference" bash scripts/coverage_video.sh \
  "runs/$ID-second" "results/$ID-second"

VIEWS=500 REFERENCE_ROOT="/path/to/$ID/eval1600positions" SPLIT="evaluation/splits/$ID.json" \
  bash scripts/coverage_video.sh "runs/$ID-o500" "results/$ID-video"
```

## How the numbers are computed

1. **Reference.** For a scene without a registered evaluation cache, `build_reference.py` samples indoor locations on the starting navigation island, within 0.25 m of the starting floor. An upward depth check filters out open sky. The default uses a fixed seed of 20260921 for the offline camera set. It selects 1,600 positions by farthest-point sampling, then renders four level views 90° apart at each location. It backprojects every fourth row and column of the finite positive clean depth and keeps one point per 5 cm voxel. The reference covers surfaces visible to this camera set. Reuse the saved files for comparisons. Collection never sees the reference.
2. **Reconstruction.** For each trained checkpoint, `coverage_series.py` calls the [checkpoint evaluator](../evaluation/checkpoint.py) in geometry-only mode. It verifies the capture prefix and model digest, renders depth from that map at the recorded training poses, integrates a TSDF mesh and samples 500,000 surface points with seed 271828.
3. **Cov10.** Count reference points whose nearest sampled surface point is strictly less than 0.10 m away, divide by the number of reference points, and multiply by 100. Coverage measures geometric completeness. Use [held-out rendering](experiments.md#evaluate-each-budget) for image quality.
4. **Δ.** Subtract the previous measured percentage from the current one before rounding. A move from 84.2% to 86.7% gives +2.5 pp. Negative values are preserved. The first reading has no delta. Between checkpoints the overlay holds the preceding reading. The picture contains no scene ID or capture count. The JSON records the corresponding capture number and frame index.

A locally generated reference and a registered benchmark cache can cover different surfaces. Keep their results separate. The clock in the video counts captures, so it cannot be used to estimate runtime.

## Run the stages separately

This is useful when changing the camera or layout. Keep the JSON sidecar beside each clean MP4. Use fresh filenames.

```bash
RUN="runs/$ID"
OUT="results/$ID-stages"
python evaluation/build_reference.py --run "$RUN" --output "$OUT/reference"
python evaluation/coverage_series.py --run "$RUN" \
  --reference-root "$OUT/reference" --output "$OUT/coverage.json"
python evaluation/replay.py --run "$RUN" --fps 30 --width 1600 \
  --hold 3 --trail 6 \
  --clean --output "$OUT/clean.mp4"
python evaluation/coverage_video.py --clips "$OUT/clean.mp4" \
  --coverage "$OUT/coverage.json" --output "$OUT/replay.mp4"
```

For a registered reference, supply `--test-views "evaluation/splits/$ID.json"` to `coverage_series.py` and set `--reference-root` to the directory with the matching `reference_surface.npy`.

## Four synchronized scenes

Export each scene separately. Use the same capture budget, growth time, frame rate and hold time for all four. Enter four registration names in reading order.

```bash
read -r -p "Four scene IDs separated by spaces: " -a ids
if [[ ${#ids[@]} == 4 ]]; then
  clips=()
  scores=()
  for ID in "${ids[@]}"; do
    clips+=("results/$ID/clean.mp4")
    scores+=("results/$ID/coverage.json")
  done
  python evaluation/coverage_video.py --clips "${clips[@]}" \
    --coverage "${scores[@]}" --output results/four-scenes.mp4
fi
```

See [camera options](replay.md#framing-and-video-options) to customize the orbit or cut height.

## 中文速查

先完成[采集](../README.md#reconstruct-a-home)，把 `RUN` 指向已有的运行目录，再执行本页的导出命令。`clean.mp4` 是带轨迹和相机的无字幕版本，`replay.mp4` 在右上角显示最近一次实测的 Cov10 和相邻测量的百分点变化。场景编号和测量帧号只记入配套的 JSON。每个已保存的检查点测量一次。第一次测量前留空，有下降时保留负值。更换显示角度只需重跑回放和合成，比较同一场景的不同算法时请复用相同的参考面。
