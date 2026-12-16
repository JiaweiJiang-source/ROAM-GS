# Incremental Gaussian video replay

The replay exporter reads a completed run and produces an H.264 MP4 with an orbiting camera, a cutaway through the ceiling, a blue-to-green trail and an orange camera frustum. A JSON file beside the video lists the scene, modes, seeds, final model hashes, checkpoint numbers and the **zero-based video frame index** of each saved map. The file names must be unused. Run from the repository root in the collection environment on a CUDA GPU. FFmpeg needs the libx264 encoder. The script uses the executable on PATH or the one supplied by imageio-ffmpeg.

For measured Cov10 in the upper right or a four-scene grid, see [coverage videos](coverage.md).

## Single view

Use a complete run directory with its observations, decisions, configuration and checkpoints. The exporter uses the latest ready checkpoint. For two runs of the same scene, it uses their latest common checkpoint. Pass `--views N` to choose a saved capture count. Remove `--clean` to display a title, capture counter and progress bar.

Replace `<id>` with the filename stem of an HSSD or HM3D registration.

```bash
ID="<id>"
RUN="runs/$ID-video"
VIEWS=300
bash scripts/o300.sh "$ID" "$RUN" --views "$VIEWS"
python evaluation/replay.py --run "$RUN" --width 1600 \
  --clean --output "results/$ID.mp4"
```

Set `VIEWS` to change the collection budget. For an early clip from the 300-capture example, stop at the saved O125 checkpoint.

```bash
python evaluation/replay.py --run "$RUN" --views 125 --width 1280 \
  --seconds 16 --hold 3 --clean --output "results/$ID-growth.mp4"
```

## Shared-camera comparison

Use a second run of the same registered scene. The example compares two seeds at a fixed observation budget and checkpoint spacing. The comparison run appears on the left.

```bash
OLD="runs/$ID-second"
python run.py --scene "$ID" --views "$VIEWS" --seed 46 --output "$OLD"
python evaluation/replay.py --compare "$OLD" --run "$RUN" \
  --labels "Seed 46" "Seed 23" --width 1024 \
  --output "results/$ID-comparison.mp4"
```

The panels share the same scale, viewing camera, capture index and checkpoint schedule. Playback time is indexed by the number of RGB-D captures. Real elapsed times and distance are recorded in `TIMELINE.json`. A panel uses the final scene bounds to keep the framing steady. Those bounds do not supply any visible geometry to earlier frames.

## What the video represents

- **Saved maps.** At each common checkpoint the native CUDA surfel rasterizer displays the actual post-update model, after verifying its checksum. The exporter hides geometry above the cut plane, shows both sides of walls and composites onto white.
- **Between checkpoints.** The exporter starts with the last saved state, or an empty map at the start. It verifies the recorded RGB-D file and pose and calls the native Gaussian insertion step for each new observation. There are no extra simulator calls, future observations or repeated training steps. The resulting frames approximate intermediate states. Use the saved checkpoints for numerical comparisons. Small changes in density can be visible when a checkpoint replaces the approximation.
- **Motion.** The trail covers the last six metres of the executed 3-D polyline. It preserves backtracking and corners. The camera advances by distance between captures and interpolates orientation using spherical linear interpolation. It can turn in place. The path and frustum are foreground annotations. Every capture has a frame at its recorded pose.
- **Timing and cost.** This is an offline export. Collection and evaluation times exclude encoding. Saving a map every 25 captures improves visual fidelity and uses more disk space. Both runs must end the requested prefix on a shared checkpoint. The renderer can reuse a validated `evaluation/trajectory.py --save-path` archive via `--trace` and `--compare-trace`.

### Framing and video options

| Option | Meaning |
| --- | --- |
| `--width` | Width in pixels per panel. Use an even number from 320 upward. |
| `--cut-z` | Absolute height in the Z-up map. Default is 0.60 m above the initial camera. Set it just below the ceiling for the floor of interest. |
| `--azimuth`, `--sweep`, `--elevation` | Starting look direction in the XY plane, total orbit angle and starting angle above horizontal in degrees. |
| `--trail` | Recent travelled distance in metres. Zero keeps the camera only. |
| `--fps`, `--seconds`, `--hold` | Frame rate, duration of the growing map and extra orbit on the final map. By default, growth lasts 24 seconds and extends as needed to show every capture. If you choose a duration, allow at least one frame per observation. |
| `--gpu-memory-fraction` | Optional limit on the PyTorch CUDA allocator. For memory pressure, decrease the panel width or export one run at a time. |

## 中文说明

运行上述命令可直接生成单景或左右对比视频。默认导出到最新的就绪检查点。对比同一场景的两次运行时，使用二者共有的最新检查点。可以用 `--views N` 指定其他已保存的检查点。如需更密的真实地图，在采集时指定 `--checkpoints $(seq 25 25 500)`。双屏共用视角和采集进度，左侧为 `--compare`，右侧为 `--run`。去掉 `--clean` 可显示标题和观测数。橙色相机沿实际三维折线运动，蓝绿线仅标出最近六米，完整折返统计见[路径分析](planner.md#distance-at-matched-coverage)。

视频旁的 JSON 用 `anchor_frames` 标明真实训练快照对应的画面，从第 0 帧计数。两个快照之间只顺序插入已经观测到的 RGB-D 高斯，未重跑优化器。基础回放不使用测试视角或参考几何。[带 Cov10 字幕的导出](coverage.md)另行读取离线评测结果。论文指标始终在已保存的真实模型上计算。
