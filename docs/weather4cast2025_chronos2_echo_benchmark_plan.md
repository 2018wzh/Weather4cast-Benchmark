# Chronos-2-ECHO × Weather4Cast 2025：面向短时降水的多模态时序预测 Benchmark 方案

> 项目定位：使用成熟 benchmark **Weather4Cast 2025**，专注于 **短时降水时序预测 / probabilistic nowcasting**，评估 Chronos-2-ECHO 相对于 Chronos-2、Aurora-style 多模态模型和图像时空模型的优势。

---

## 1. 项目目标

本方案使用 **Weather4Cast 2025 Cumulative Rainfall Prediction** 作为主要 benchmark，将其从传统“卫星图像到降水结果”的任务，重新组织为更适合课程项目的 **多模态时序预测任务**：

```text
过去 1 小时卫星图像序列 + ROI 级时序统计特征 + 时间/区域协变量
→ 未来 4 小时指定 32×32 雷达区域累计降雨量的概率分布
```

本实验的核心目标是验证：

1. **Chronos-2-ECHO 是否比 Chronos-2 更好**  
   验证卫星图像 token / 空间天气形态能否补充纯数值时序模型。

2. **Chronos-2-ECHO 是否比 image-only baseline 更好**  
   验证不是只靠图像分类，而是 Chronos-2 的时序建模与 covariate/group attention 对任务有帮助。

3. **Chronos-2-ECHO 是否能在 unseen regions 上保持泛化**  
   验证其作为“基础模型 + 轻量多模态适配器”的优势。

---

## 2. Benchmark 选择

### 2.1 选择 Weather4Cast 2025 的原因

Weather4Cast 2025 是成熟天气预测 benchmark，强调：

- 高分辨率雷达降雨数据；
- 多模态、多尺度、多任务；
- 下游任务泛化能力；
- probabilistic forecasting；
- cumulative rainfall 与 rare event prediction。

本项目选择其中的 **Competition #1: Cumulative Rainfall**，原因是它最适合转化为时序预测任务：

| 特性 | 对 Chronos-2-ECHO 的意义 |
|---|---|
| 输入是过去 1 小时天气观测 | 对应短历史窗口时序预测 |
| 输入包含 11-band satellite images | 提供真实图像模态，而不是合成图像 |
| 输出是未来 4 小时累计降雨 | 是明确的未来时序预测目标 |
| 官方主指标是 CRPS | 适合 Chronos-2 / ECHO 的概率预测输出 |
| 测试区域包含 unseen regions | 可测试跨区域泛化能力 |

---

## 3. 官方任务设定

### 3.1 输入

Weather4Cast 2025 提供预测时间窗口之前 **1 小时** 的输入。卫星数据为 11 个光谱通道的图像序列，每张卫星图像覆盖 15 分钟。

可以抽象为：

```python
satellite_input: [T_in, C, H, W]
T_in = 4          # 过去 1 小时，每 15 分钟一帧
C    = 11         # 11-band spectral satellite images
H,W  = 252,252    # 上下文区域，具体以官方数据为准
```

### 3.2 输出

Cumulative Rainfall 任务要求预测未来 **4 小时**内指定小区域的累计降雨。目标区域是 OPERA radar 高分辨率网格上的 **32×32 像素区域**。

可以抽象为：

```python
y_target = cumulative_rainfall_4h_over_32x32_roi
```

如果训练阶段有未来 16 个 15 分钟降雨率：

```python
# rain_rate_future: [16, 32, 32]
# rain rate 单位通常按 per hour 表示
cumulative_4h = rain_rate_future.mean(axis=(0, 1, 2)) * 4
```

或者：

```python
cumulative_4h = rain_rate_future.sum(axis=0).mean() / 4
```

两种写法本质上都对应 16 个 15 分钟 time slots 聚合为 4 小时累计降雨。

### 3.3 官方提交格式

官方要求提交 eCDF，即每个 case 的经验累积分布函数。每行包含三列：

```text
case_id, cumulative_rain_value, cumulative_probability
```

非概率预测也可以提交：

```text
case_id, forecast_value, 1.0
```

但本项目建议使用概率预测，以充分对齐官方 CRPS 指标。

---

## 4. 本项目任务定义

本项目不直接做整张未来雷达图像生成，而是专注于 **ROI-level probabilistic time-series forecasting**。

### 4.1 任务形式

```text
Input:
  - 过去 1 小时 11-band satellite image sequence
  - ROI 坐标与区域信息
  - ROI 级 satellite statistics time series
  - 时间特征：hour, month, season
  - 可选：历史 radar / rain-rate context

Output:
  - 未来 4 小时 ROI 累计降雨量概率分布
```

形式化表示：

```text
X_sat[t-3:t] + X_roi_stat[t-3:t] + C_region + C_time
→ P(y_cum_4h)
```

其中：

- `X_sat`：卫星图像序列；
- `X_roi_stat`：从 ROI 或 ROI 周边区域提取的数值时序；
- `C_region`：区域、经纬度、ROI 坐标等协变量；
- `C_time`：月份、小时、季节等时间协变量；
- `y_cum_4h`：未来 4 小时累计降雨量。

---

## 5. 数据处理方案

### 5.1 原始数据读取

预期文件类型包括：

```text
weather4cast2025/
  train/
    *.h5
  test/
    *.h5
  dictionaries/
    roxi_0008.csv
    roxi_0009.csv
    roxi_0010.csv
```

每个 dictionary 文件通常包含 case 与 h5 index、年份、timeslot、ROI 坐标之间的映射关系：

```text
case_id, year, timeslot_start, timeslot_end,
x_top_left, x_bottom_right,
y_top_left, y_bottom_right
```

### 5.2 样本构造

对每个 case：

1. 根据 `timeslot_start:timeslot_end` 读取 4 帧 satellite 输入；
2. 根据 ROI 坐标裁剪或定位 32×32 radar target 区域；
3. 从 satellite 图像中提取 ROI 周边 patch；
4. 构造 ROI-level 数值时序特征；
5. 对训练集，从未来 16 个 radar slots 计算 4h cumulative rainfall；
6. 对测试集，只生成预测和提交文件。

### 5.3 ROI 数值特征

建议提取以下统计量：

```text
for each time step and satellite channel:
  - ROI mean
  - ROI max
  - ROI min
  - ROI std
  - surrounding context mean
  - surrounding context max
```

形成：

```python
roi_series: [4, C_stat]
```

例如：

```text
C_stat = 11 channels × 4 statistics = 44
```

### 5.4 图像输入

图像分支可使用：

```python
sat_patch: [4, 11, 128, 128]
```

推荐从 ROI 中心周围裁剪较大的上下文区域，而不只裁剪 32×32，因为强降水通常与周边云团结构有关。

---

## 6. 模型设计

## 6.1 Baseline 1：Climatology / Mean Baseline

最简单基线：预测训练集中相同区域、月份或总体累计降雨分布。

用途：确认模型至少优于常数预测。

---

## 6.2 Baseline 2：MLP / LightGBM

输入 ROI-level 统计特征：

```text
flatten([4, C_stat]) + region features + time features
```

输出：

```text
cumulative rainfall point value
或 rainfall bins probability
```

用途：验证表格/统计特征是否已经足够。

---

## 6.3 Baseline 3：ConvGRU / 3D CNN

输入原始卫星图像序列：

```python
[4, 11, H, W]
```

输出累计降雨量或概率分布。

用途：作为传统时空深度学习基线。

---

## 6.4 Baseline 4：SaTformer-style Video Transformer

参考 Weather4Cast 2025 强基线，将任务视为 **video-to-scalar / video-to-distribution**：

```text
4-frame satellite video → cumulative rainfall distribution
```

关键点：

- 使用 patch embedding；
- 使用 space-time attention；
- 将降雨回归转化为 classification over rainfall bins；
- 使用 class-weighted loss 处理长尾分布。

---

## 6.5 Baseline 5：Chronos-2

Chronos-2 只使用数值化时序和协变量：

```text
Input:
  roi_series: [4, C_stat]
  region_id / coordinates
  hour / month / season

Output:
  q10 / q50 / q90
  or rainfall distribution
```

用途：验证纯时序基础模型在 Weather4Cast 2025 上的表现。

---

## 6.6 Baseline 6：Aurora-style Multimodal Model

Aurora-style baseline 使用：

```text
satellite image tokens + roi time series
```

但 Weather4Cast 2025 没有自然语言文本，因此 Aurora-style 在本任务中主要体现图像模态能力，而不是文本事件能力。

---

## 6.7 主方法：Chronos-2-ECHO

Chronos-2-ECHO 包含三部分：

```text
1. Chronos-2 branch
   - 建模 ROI-level 多变量时序和协变量

2. Image branch
   - CNN / ViT / Swin / DINOv3 / Video Transformer
   - 编码 4-frame × 11-channel satellite image sequence

3. ECHO Adapter
   - 使用 cross-attention 将 image tokens 注入 Chronos hidden states
   - 使用 event gate 控制图像模态对预测残差的影响
   - 输出 rainfall distribution 或 quantiles
```

### 6.7.1 模型结构示意

```mermaid
flowchart LR
    A[Satellite sequence<br/>4×11×H×W] --> B[Image Encoder<br/>CNN/ViT/Video Transformer]
    C[ROI-level time series<br/>4×C_stat] --> D[Chronos-2 Branch]
    E[Region/time covariates] --> D
    B --> F[ECHO Cross-Attention Adapter]
    D --> F
    F --> G[Rainfall Distribution Head]
    G --> H[eCDF / Quantiles / CRPS]
```

### 6.7.2 ECHO Adapter 形式

```text
H_ts = Chronos2(roi_series, covariates)
Z_img = ImageEncoder(satellite_sequence)

H_echo = CrossAttention(
    query = H_ts,
    key   = Z_img,
    value = Z_img
)

gate = sigmoid(MLP([H_ts, H_echo]))
H_fused = H_ts + gate * H_echo

output = DistributionHead(H_fused)
```

### 6.7.3 输出头

推荐输出 rainfall bins 的概率分布：

```python
bins = [0, 8, 16, ..., 512]
prob = softmax(head(H_fused))
cdf  = cumsum(prob)
```

可选输出：

```text
q10, q50, q90
```

但官方提交更适合 eCDF，因此 bins distribution 更推荐。

---

## 7. 训练目标

### 7.1 分类式概率预测

将累计降雨量离散到 bins：

```python
label = digitize(y_cum_4h, bins)
loss = weighted_cross_entropy(logits, label)
```

适合处理长尾降水分布。

### 7.2 CRPS-oriented training

如果直接优化概率分布，可使用离散 CRPS / Ranked Probability Score：

```python
cdf_pred = torch.cumsum(prob_pred, dim=-1)
cdf_true = one_hot_cdf(label)
loss = torch.mean((cdf_pred - cdf_true) ** 2)
```

### 7.3 混合损失

推荐：

```text
Loss = WeightedCE + λ * DiscreteCRPS
```

其中：

```text
λ = 0.1 ~ 1.0
```

---

## 8. 评测指标

### 8.1 主指标

| 指标 | 说明 |
|---|---|
| CRPS | 官方主指标，评价概率分布质量 |

### 8.2 辅助指标

| 指标 | 说明 |
|---|---|
| MAE | 点预测中位数或期望值误差 |
| RMSE | 对极端误差更敏感 |
| Rainy-MAE | 只在真实有雨样本上计算 |
| Heavy-rain Recall | 强降雨样本召回率 |
| Region-wise CRPS | 评价跨区域泛化 |
| Reliability Diagram | 概率校准曲线 |

### 8.3 分桶评估

建议按真实累计降雨量分桶：

```text
No rain:       y = 0
Light rain:    0 < y <= 10
Moderate rain: 10 < y <= 30
Heavy rain:    30 < y <= 80
Extreme rain:  y > 80
```

报告每个分桶的：

```text
CRPS / MAE / Recall / Sample Count
```

这样能避免模型只在无雨样本上看起来表现很好。

---

## 9. 对比实验设计

### 9.1 主实验表

| 模型 | 输入 | 输出 | 目的 |
|---|---|---|---|
| Climatology | region/time 统计 | eCDF | 常数概率基线 |
| MLP / LightGBM | ROI 统计特征 | value / eCDF | 表格特征基线 |
| ConvGRU / 3D CNN | satellite video | value / eCDF | 时空图像基线 |
| SaTformer-style | satellite video | bins distribution | Weather4Cast 强基线 |
| Chronos-2 | ROI-level time series + covariates | quantile / distribution | 纯时序基础模型 |
| Aurora-style | satellite image tokens + time series | distribution | 多模态基线 |
| Chronos-2-ECHO | image tokens + Chronos-2 time-series branch | distribution | 主方法 |

### 9.2 消融实验

| 消融项 | 设置 | 目的 |
|---|---|---|
| ECHO w/o image | 去掉 satellite image encoder | 验证图像模态贡献 |
| ECHO w/o Chronos-2 | 只保留 image encoder + head | 验证时序基座贡献 |
| ECHO w/o event gate | cross-attention 后直接融合 | 验证门控融合贡献 |
| ECHO w/o covariates | 去掉 region/time features | 验证协变量贡献 |
| ECHO CE only | 只用 WeightedCE | 验证 CRPS loss 贡献 |
| ECHO CRPS only | 只用 CRPS loss | 验证分类监督贡献 |

### 9.3 泛化实验

按区域划分：

```text
Seen regions validation
Unseen regions test
```

报告：

```text
region-wise CRPS
region-wise MAE
heavy-rain recall by region
```

---

## 10. 实验流程

### 10.1 数据准备

```bash
# 1. 注册 Weather4Cast 2025 账号并下载数据
# 2. 解压数据
mkdir -p data/weather4cast2025

# 3. 组织目录
weather4cast2025/
  raw/
  processed/
  splits/
  submissions/
```

### 10.2 预处理脚本

```bash
python scripts/preprocess_w4c25.py \
  --raw_dir data/weather4cast2025/raw \
  --out_dir data/weather4cast2025/processed \
  --task cumulative_rainfall \
  --roi_patch_size 128
```

输出：

```text
processed/
  train_samples.parquet
  val_samples.parquet
  test_samples.parquet
  satellite_patches.zarr
  targets.npy
```

### 10.3 训练

```bash
python train.py \
  --config configs/w4c25_echo.yaml \
  --model chronos2_echo \
  --loss weighted_ce_crps \
  --bins 64
```

### 10.4 评测

```bash
python evaluate.py \
  --checkpoint outputs/echo/best.ckpt \
  --split val \
  --metrics crps mae rmse rainy_mae heavy_recall region_crps
```

### 10.5 生成提交

```bash
python make_submission.py \
  --checkpoint outputs/echo/best.ckpt \
  --test_dir data/weather4cast2025/processed/test \
  --out_zip submissions/chronos2_echo_w4c25.zip
```

---

## 11. 代码目录建议

```text
chronos2-echo-w4c25/
  README.md
  configs/
    w4c25_echo.yaml
    w4c25_chronos2.yaml
    w4c25_satformer.yaml
  data/
    README.md
  scripts/
    preprocess_w4c25.py
    make_splits.py
    make_submission.py
  src/
    datasets/
      w4c25_dataset.py
    models/
      image_encoder.py
      chronos2_branch.py
      echo_adapter.py
      rainfall_head.py
      baselines.py
    losses/
      crps.py
      weighted_ce.py
    metrics/
      rainfall_metrics.py
    utils/
      h5_reader.py
      ecdf.py
  train.py
  evaluate.py
  notebooks/
    01_data_check.ipynb
    02_visualize_predictions.ipynb
    03_error_analysis.ipynb
  outputs/
  submissions/
```

---

## 12. 结果展示设计

报告中建议包含以下图表：

| 图表 | 说明 |
|---|---|
| 真实 vs 预测累计降雨分布 | 展示概率预测质量 |
| CRPS 对比柱状图 | 主结果 |
| 按降雨强度分桶 MAE/CRPS | 展示强降雨能力 |
| Region-wise CRPS heatmap | 展示跨区域泛化 |
| Reliability diagram | 展示概率校准 |
| 消融实验表 | 证明 ECHO 结构有效 |
| 典型 case 可视化 | 展示卫星图像、ROI、预测分布 |

---

## 13. 预期结论

如果实验成功，应形成以下结论链：

```text
Chronos-2-ECHO > Chronos-2
说明真实卫星图像模态对短时降水预测有增益。

Chronos-2-ECHO > image-only baseline
说明 ROI-level 时序建模和 covariate/group attention 有价值。

Chronos-2-ECHO > ECHO w/o image / w/o gate
说明提升来自多模态 cross-attention / event gate，而不是简单参数增加。

Chronos-2-ECHO 在 unseen regions 上保持优势
说明该结构具备较好的跨区域泛化能力。
```

---

## 14. 风险与简化方案

### 14.1 数据量和算力风险

Weather4Cast 数据较大，图像输入较重。若算力不足，可采用：

1. 只使用 Cumulative Rainfall 任务；
2. 只使用部分区域和年份做课程实验；
3. 将 satellite patch 从 252×252 缩放到 128×128 或 64×64；
4. 冻结图像 encoder，只训练 ECHO adapter 和输出头；
5. 先用 ROI-level 统计特征跑通 Chronos-2 / MLP baseline。

### 14.2 模型复杂度风险

若无法接入完整 Chronos-2，可以先实现：

```text
PatchTST / iTransformer branch + ECHO Adapter
```

在报告中说明其作为 Chronos-2-ECHO 的轻量替代实验。

### 14.3 官方提交风险

如果无法完成 leaderboard 提交，则采用：

```text
官方数据 + 固定 validation split + 本地 CRPS/MAE/RMSE 评测
```

这样仍然是成熟 benchmark，不属于自造数据集。

---

## 15. 最小可完成版本

如果课程时间有限，建议完成以下版本：

```text
Dataset:
  Weather4Cast 2025 Cumulative Rainfall

Models:
  1. Climatology
  2. MLP / LightGBM
  3. Chronos-2 or PatchTST time-series branch
  4. Image-only CNN/ViT baseline
  5. Chronos-2-ECHO

Inputs:
  ROI-level 4-step satellite statistics
  + 4-frame satellite patch
  + region/time covariates

Outputs:
  64-bin cumulative rainfall distribution

Metrics:
  CRPS, MAE, Rainy-MAE, Heavy-rain Recall

Ablations:
  w/o image
  w/o covariates
  w/o event gate
```

---

## 16. 推荐配置

```yaml
benchmark: Weather4Cast2025
competition: CumulativeRainfall
input_steps: 4
input_interval_minutes: 15
forecast_horizon_hours: 4
satellite_channels: 11
roi_size: 32
image_patch_size: 128
rainfall_bins: 64
loss:
  weighted_ce: 1.0
  discrete_crps: 0.5
metrics:
  - CRPS
  - MAE
  - RMSE
  - Rainy-MAE
  - Heavy-rain-Recall
  - Region-wise-CRPS
models:
  - Climatology
  - MLP
  - ConvGRU
  - SaTformer-style
  - Chronos-2
  - Aurora-style
  - Chronos-2-ECHO
```

---

## 17. 参考链接

- Weather4Cast 2025 Challenge: https://weather4cast.net/neurips2025/challenge/
- Weather4Cast 2025 Cumulative Rainfall: https://weather4cast.net/neurips2025/competitions/w4c25-cum1/
- Weather4Cast 2025 Access: https://weather4cast.net/neurips2025/access/
- Weather4Cast GitHub starting kit: https://github.com/iarai/weather4cast
- SaTformer paper: https://arxiv.org/abs/2511.11090
- ConvGRU Weather4Cast 2025 solution: https://arxiv.org/abs/2511.11197
- DINOv3 frozen encoder Weather4Cast 2025 solution: https://arxiv.org/abs/2511.10894

---

## 18. 一句话总结

本方案将 Weather4Cast 2025 Cumulative Rainfall 从“卫星图像任务”整理为 **ROI-level 多模态概率时序预测 benchmark**：Chronos-2 负责建模短历史时序与协变量，ECHO adapter 注入卫星图像 token，最终输出未来 4 小时累计降雨 eCDF，并用官方 CRPS 及强降雨分桶指标评估模型在真实天气图像 benchmark 上的多模态优势。
