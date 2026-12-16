# 数据与评测

本包附带场景配置、七份留出相机列表与评测代码。场景模型、纹理、RGB 缓存和参考点云需另行准备。HSSD、HM3D 的默认配置 `paper10` 使用 512 × 512 RGB-D、60° × 60° 视场角和零深度噪声，有效深度为 0.1 至 5 米（含边界）。相机可在三维空间移动，横滚固定，采集俯仰角为 −60°、0° 或 60°。每张采集帧做 10 次优化。一次 500 帧的连续任务会在 O100、O300 和 O500 分别保存完成 1,000、3,000 和 5,000 次优化后的模型。虚拟路径采样不触发传感器。测试集不参与规划或训练。

默认随机种子为 23，起点由场景配置决定。切换种子会改变随机序列，起点保持不变。三个数据集都可以通过 `--views N` 自定义采集预算。Replica 在未指定时使用各场景配置中的 `registered_views`，即 80 或 200 帧。论文中的 Replica 实验使用每场景 1,000 个留出视角，这些相机需另行准备。

若要生成项目主页同款单场景或四宫格视频，请看[带 Cov10 的导出示例](coverage.md)。主页的八个场景使用独立生成的离线参考面。下文的七份固定评测列表另有对应的参考面哈希。

## 放置场景

按 [README 目录树](../README.md#datasets) 放置数据并保留官方文件名。把 `<id>` 换成 `configs/scenes/<id>.json` 中的配置名。程序根据配置读取数据集内部的完整文件名。数据集放在其他位置时，`--data-root` 可以指定下列目录。

- HSSD 使用包含 `hssd-hab.scene_dataset_config.json`、`scenes/`、`stages/` 和 `objects/` 的目录。场景实例会引用家具和纹理资源。
- HM3D 使用直接包含各个场景子目录的 `val/` 目录。
- Replica 使用各个场景子目录的父目录，并保留每个场景的纹理和 `habitat/` 文件。

运行入口和各场景参数见项目 README。运行时导出的 `observations/00000.npz` 等记录的是实际采集位姿。`rgb` 为 HWC uint8，`depth` 以米为单位，含无效负值，`K` 为像素内参。`c2w` 是 ActiveGS 的 Z 向上世界坐标系下的 OpenCV 相机到世界变换。评测时使用同一坐标系。已保存的归一化相机内参和像素内参在调用原生渲染器时由适配层转换。

## 新视角 RGB

`evaluation/splits/<id>.json` 提供了七个场景的留出相机列表，每份包含 3,000 个视角（750 个位置，每个位置 4 个朝向）。其中两份沿用已有子集，其余五份从原始 6,400 个视角中按相同规则选取。先按 xyz 排序，从第一个位置开始，迭代选择离已选集合最远的位置。每种初始朝向偏移（0°、30°、60°）各选 250 个位置，每处保留四个相差 90° 的朝向。每份列表都保留原始编号、位姿、相机与参考表面的 SHA-256。其他场景请使用相应的已注册测试相机。所有评测相机必须在测试前确定。

### 复现实验的三个预算点

HSSD 和 HM3D 默认使用 seed 23。预算为 300 帧时，每 25 帧保存一次。其他预算会保存末帧以及已经达到的 O100 和 O300，也可以通过 `--checkpoints` 自定义保存点。它会在离开房间前检查附近表面，并估计前往补扫位置途中可能出现的重复行程。见 [O300 复现与补扫评估](inspection.md)。如需从同一条轨迹评测 O100、O300、O500，请把下面的数据和缓存路径换为本地路径。

```bash
ID="<id>"
RUN="runs/$ID-o500"
REF="/path/to/$ID/eval1600positions"
python run.py --scene "$ID" --output "$RUN" --views 500 --checkpoints 100 300 500
for O in 100 300 500; do
  python evaluation/checkpoint.py --run "$RUN" --views "$O" \
    --test-views "evaluation/splits/$ID.json" --reference-root "$REF" \
    --output "results/$ID-o500/O$O"
done
python evaluation/trajectory.py --run "$RUN" --views 100 300 500 \
  --output "results/$ID-o500/trajectory.json"
```

`summary.json` 汇总该预算点的 PSNR、Cov10、Cov5、Chamfer、累计路径和墙钟时间。计时截至第 O 帧完成更新与反馈，包含初始化和此前的存盘开销，不含该次检查点写盘与离线评测。轨迹脚本按实际三维折线统计路程，沿弧长间隔至多 10 cm 采样。若采样点距 2 米弧长之前的轨迹采样点不超过 40 cm，则计入重复路程。该指标包含必要的门口折返。建议同时比较绝对重复路程和占比。

如需导出主页风格的旋转剖视图，见[单场景与同进度双屏视频](replay.md)。视频只读取已经采集的 RGB-D 和地图，真实评测使用原始检查点。

若重点关注探索阶段的折返，采集时可加 `--checkpoints $(seq 25 25 500)`。对中间检查点增加 `--geometry-only` 就能省去 RGB 评测。用 [growth.py](planner.md#distance-at-matched-coverage) 对齐首次测到 Cov10 达到 80%、90%、95% 的检查点。它统计上文的重复路程，并在其中单列与至少一段旧轨迹夹角 ≥120° 的反向折返。若一个检查点跨越多个阈值，则合并区间并按实测覆盖率增量计算每提升一个百分点所需的米数。未达到的阈值保持空值。这些阈值只用于离线分析，真实覆盖率不参与在线决策。

### 直接评估单张地图的 RGB

在项目根目录中设置实际运行目录。先完成采集以得到模型和有效的 `CONFIG.json`。

```bash
ID="<id>"
RUN="runs/$ID"
MODEL="$RUN/map/map_final.th"
python evaluation/evaluate.py views \
  --model "$MODEL" --first-observation "$RUN/observations/00000.npz" \
  --test-views "evaluation/splits/$ID.json" --habitat-config "$RUN/CONFIG.json" \
  --output "results/$ID-rgb.json"
```

这个命令按照留出位姿调用 Habitat 生成同位姿真实 RGB，与原生 Gaussian 渲染逐视角比较。配置中数据路径需要指向本机资产。结果标记为 `regenerated_habitat`。资产、光照或 Habitat 版本变化可能改变参考像素。若已有注册缓存，可把 `--habitat-config ...` 改为 `--reference-root path/to/evaluation_cache`。缓存应有原始 `cameras.json` 和 `references/{original_index:03d}.npz`，每帧含 `rgb`。加载时核对 `cameras.json` 的 SHA-256。缓存图由用户提供。保留了完整 `TEST_VIEWS.json` 的用户可以搭配 `--subset` 读取原格式的 `zero_based_registered_indices`。

默认报告各留出帧 PSNR 的算术平均。像素在 [0,1]，每帧使用 `-10 log10(MSE + 1e-8)`。加 `--perceptual` 同时报 SSIM、AlexNet LPIPS 及相应逐帧值。首次运行 LPIPS 需要预训练权重，离线服务器可预置 Torch 缓存。同一评测可接受采集导出的原生 `.th` 或相同状态字典格式的 `model.pt`。在发布协议下主张几何或外观收益时，应使用输出的原生地图渲染结果。

已有成对图像可在 CPU 上直接评测。两个目录中文件的 stem 集合必须相同，可读取常见 RGB PNG、JPEG 或带 `rgb` 字段的 NPZ。8 位图或 JPEG 编码会引入量化差异，研究评测优先原始浮点预测。此命令不需要 Habitat、CUDA 或场景模型。

```bash
python evaluation/evaluate.py images --predictions predictions --ground-truth heldout_rgb \
  --output results/paired_rgb.json
```

## 从原生地图生成网格并评估几何

```bash
python evaluation/evaluate.py fuse --model "$MODEL" --observations "$RUN/observations" \
  --output "results/$ID-mesh.ply"
python evaluation/evaluate.py geometry --mesh "results/$ID-mesh.ply" \
  --reference path/to/reference_surface.npy --output "results/$ID-geometry.json"
```

`fuse` 在已采集相机位姿渲染模型深度及颜色，将正且有限、opacity ≥ 0.5 的预测深度融入 Open3D TSDF。体素为 2 cm，截断距离 8 cm。输入为最终地图时使用全部采集帧。若评测第 100 张观测后保存的地图，须使用该检查点并传 `--count 100`。融合使用预测几何。保持原生 3DGS 渲染器需要 CUDA。几何评分只需要 CPU。

`reference_surface.npy` 是已注册、单位为米、与地图在同一世界坐标系的 N×3 参考点。历史评测使用注册的 6,400 相机可见参考表面。文件的 SHA-256 应等于对应 splits JSON 的 `reference_surface_sha256`。它与整场景资产、从 3,000 个 RGB 留出视角新采样的参考点，其覆盖范围可能不同。该文件需从实验注册缓存提供，或在自定义评测中使用明确记录来源的参考表面。跨状态实验每种新状态应有独立的真实参考表面。

`geometry` 按三角形面积从重建网格抽取 500,000 点（种子 271828），直接在公共坐标系中查询最近邻。Cov5 和 Cov10 为参考点到重建点距离分别小于 5 cm、10 cm 的比例。Chamfer 为两个方向平均距离的均值，以 cm 为单位。若已有采好的重建表面点，可用 `--points predicted_surface.npy` 代替 `--mesh`。

## 导出 Gaussian PLY

```bash
python evaluation/evaluate.py ply --model "$MODEL" --output "results/$ID-splats.ply"
```

该 PLY 保存中心、SH DC、opacity、log-scale 和单位四元数，可在 Gaussian viewer 中查看。尺度已经应用原生渲染器的 `scale_factor` 和 5 cm 上限，零厚度在导出时以 1e-12 m 表示。这份 PLY 和 TSDF 输出的三角网格用途不同。继续渲染、更新地图应使用原生检查点。
