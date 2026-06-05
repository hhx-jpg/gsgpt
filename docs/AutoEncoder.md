# GaussianGPT AutoEncoder 复现执行手册

本文档基于根目录 `gsgpt.pdf` 核验后重写，目标是把 AutoEncoder 部分从“论文蓝图”整理成可执行、可验收、可提交的工程任务。

当前约束：

- 可用环境：`conda activate dl_env`
- 缺失依赖：写入 `requirements.txt`，并在 `dl_env` 中安装
- 本文档只保留 AutoEncoder 相关待办；新 pull 中已经存在且无需新建的任务已从待办区移除
- 代码实现需等确认后再执行

---

## 1. 论文核验结论

依据：`gsgpt.pdf` Section 3.1、Section 4.2、Appendix C。

### 1.1 论文确定项

1. 输入是连续 3D Gaussian primitives，属性包括 position、opacity、size/scale、rotation、color。
2. Gaussian 按位置分配到世界坐标网格的 voxel 中。
3. 绝对位置需要替换为相对 voxel center 的 offset。
4. 一个 voxel 中存在多个 Gaussian 时，需要随机子采样，再形成 voxel 级输入特征。
5. 每个 Gaussian 属性使用独立轻量 encoder head；head 输出 concat 后进入 sparse 3D CNN。
6. Encoder/Decoder 继承 L3DG 的 sparse 3D CNN 结构。
7. GaussianGPT 用 LFQ 替代 L3DG 的 VQ。
8. Encoder 输出 `z` 通过 sign 离散成 0/1，并映射为 codebook index。
9. Decoder 上采样层中有 occupancy prediction，用 BCE 监督。
10. 重建监督由重渲染损失、occupancy loss、LFQ entropy loss 组成。
11. Scene autoencoder:
    - base voxel size: `0.025 m`
    - 3 个 downsampling stages
    - latent voxel size: `0.20 m`
    - scene 不建模 view-dependent appearance
    - codebook size: `4096`
    - `lambda_rgb=7.5`
    - `lambda_perc=0.3`
    - 每 step 12 张图
    - effective batch size: 8
12. Object autoencoder:
    - 128^3 grid
    - 2 个 downsampling stages
    - 使用 first-order spherical harmonics
    - codebook size: `4096`
    - `lambda_rgb=12.5`
    - `lambda_perc=0.1`
    - 每 step 4 张图
    - effective batch size: 24
13. `lambda_occ=1.0`、`lambda_lfq=0.1` 对 scene/object 相同。
14. AutoEncoder 使用 Adam，初始学习率 `1e-4`，cosine decay 到初始值的 10%。
15. Chunk sampling:
    - 每 step 最多采样 10 个候选 chunk
    - AutoEncoder 最小 occupancy threshold 为 `0.2`
    - 若无候选满足阈值，使用 occupancy 最高的 chunk
16. Camera sampling:
    - 按 chunk 可见性优先采样
    - 3D-FRONT 使用 depth map 与 chunk 边界计算可见区域
    - 采样 `8x` 候选图像后按可见分数比例采样
    - ASE 使用 projected chunk bounding box heuristic
17. Encoder head:
    - 每个属性先 `Linear`
    - 维度扩大 `16x`
    - 后接保持维度的 Residual MLP block
18. Decoder head:
    - 每个属性独立 head
    - 两个 64-channel Residual MLP block
    - 最后 Linear 到属性维度
    - 预测 scale、opacity、quaternion、color、coordinate offset、可选 SH
19. Feature representation:
    - scale 使用 world-space size，并通过 softplus activation
    - opacity 在 logit space，clamp 到 `[-10, 10]`
    - color clamp 到 `[0, 1]`
    - quaternion 标准化
    - offset 是 unbounded world-space value
    - 各特征需缩放到相近量级以稳定训练

### 1.2 论文未完全公开、需要工程推断的项

1. L3DG residual block 的精确实现细节。
2. LFQ 中 4-channel latent 与 4096 codebook index 的精确 bit allocation。
3. LFQ entropy loss 的完整实现细节。
4. occupancy pruning 的 inference threshold。
5. decoder occupancy target 在 MinkowskiEngine 坐标图上的精确构造方式。
6. final projection bias 的具体常数。

默认复现策略：

- 对论文确定项严格实现。
- 对未公开项采用可解释、可测试、可配置的实现，并在代码注释中标注为 inferred。
- LFQ 默认实现为：`latent_channels=4`，通过独立 bit projection 生成 `log2(4096)=12` 个 bit logits，STE 离散成 token index，再通过 projection 回到 4-channel quantized latent 供 decoder 使用。该映射是工程推断，不声称为论文原始实现。

---

## 2. 新 pull 后代码完成度核查

### 2.1 已存在，已从待办中新建类任务移除

以下内容已经在当前代码目录中出现，后续不再安排“从零新建”，只安排修正、补全和测试：

1. AutoEncoder 相关文件已存在：
   - `nanochat/autoencoder.py`
   - `nanochat/sparse_autoencoder.py`
   - `nanochat/gaussian_grid.py`
   - `scripts/gsgpt_train_autoencoder.py`
2. 基础 Gaussian-to-grid 投影函数已存在：
   - `project_gaussians_to_grid(...)`
   - 当前已支持 voxel assignment、relative offset、unique voxel 聚合、每 voxel 随机子采样骨架
3. 基础 Gaussian 属性 encoder head 已存在：
   - `GaussianEncodingHeads`
   - 当前是统一 `hidden_dim=32` 的简化版
4. Sparse CNN block 骨架已存在：
   - `ResBlock`
   - `DownBlock`
   - `UpBlock`
   - `Sparse3DAutoencoder`
5. LFQ 类骨架已存在：
   - `LFQ.forward(...)`
   - `LFQ.indices_to_latents(...)`
6. AutoEncoder 训练脚本骨架已存在：
   - chunk sampling
   - VGG perceptual loss
   - Gaussian rasterizer 调用
   - Adam + cosine decay
   - checkpoint 保存
7. GPT 侧 latent token serialization 已存在，且不属于本阶段 AutoEncoder 待办：
   - `nanochat/serialization.py`

### 2.2 已存在但不能视为完成的关键问题

这些内容不再作为“新建任务”，但必须作为待办修正：

1. 3D-FRONT depth mask 当前采用 projected bbox + depth-valid 的保守实现，尚未接入数据集专用 unprojection 精确边界。

### 2.3 当前进度判断

新 pull 后，AutoEncoder 部分处于“原型骨架已合入，但论文级复现尚未完成”的状态。

建议进度估计：

- 文件与入口骨架：已完成约 70%
- 论文超参录入：已完成约 50%
- Gaussian feature contract：已完成约 25%
- Sparse CNN 论文一致性：已完成约 35%
- LFQ 论文一致性：已完成约 30%
- Loss 与训练闭环：已完成约 25%
- 可测试性与可复现实验：已完成约 10%

综合判断：AutoEncoder 复现约 30%-35%。下一阶段重点不是继续堆新文件，而是把现有骨架修正成论文一致、可运行、可测试的实现。

---

## 3. 最终待办任务规划

以下是确认后要执行的 AutoEncoder 复现任务。每一步完成后都给出对应 commit 语句。

### Step 0. 环境与依赖落地

目标：

- 创建或更新 `requirements.txt`
- 在 `dl_env` 中安装 AutoEncoder 必需依赖
- 明确 Windows/conda 下 MinkowskiEngine 与 diff-gaussian-rasterization 的安装状态

待办：

1. 检查 `dl_env` 中是否已有：
   - `torch`
   - `torchvision`
   - `MinkowskiEngine`
   - `diff_gaussian_rasterization`
   - `plyfile`
   - `opencv-python`
   - `imageio`
2. 将缺失依赖写入 `requirements.txt`。
3. 执行安装。
4. 运行 import smoke test。

验收：

```bash
conda activate dl_env
python - <<'PY'
import torch
import torchvision
import MinkowskiEngine
print(torch.__version__)
PY
```

Commit:

```bash
git add requirements.txt docs/AutoEncoder.md
git commit -m "chore: add autoencoder runtime dependencies"
```

执行结果（2026-06-05）：

1. `dl_env` 已安装：
   - `torch`
   - `torchvision`
   - `ninja`
   - `plyfile`
   - `opencv-python`
   - `imageio`
2. `MinkowskiEngine==0.5.4` 安装失败：
   - `pip install -r requirements.txt` 首次失败原因：build isolation 中找不到 `torch`
   - `pip install --no-build-isolation MinkowskiEngine` 失败原因：包元数据阶段明确报错 `Windows is currently not supported`
3. `diff_gaussian_rasterization` 安装失败：
   - PyPI 无 `diff-gaussian-rasterization` 包
   - 官方 GraphDECO git 源码包首次失败原因：build isolation 中找不到 `torch`
   - `--no-build-isolation` 后失败原因：当前 `dl_env` 为 CPU 版 torch，且 `CUDA_HOME` 未设置
4. 当前环境结论：
   - Windows + CPU-only `dl_env` 可以继续实现和测试纯 PyTorch 的 Gaussian feature contract、LFQ、head shape、serializer 对接
   - 依赖 `MinkowskiEngine` 的 sparse CNN forward 与依赖 CUDA rasterizer 的 re-rendering loss 需要 Linux/WSL2 或 CUDA 编译环境

### Step 1. 统一 Gaussian 数据契约与特征表示

目标：

- 明确 scene/object 输入字段、shape、activation、normalization
- 去掉训练脚本里的隐式字段猜测

待办：

1. 在 `nanochat/gaussian_grid.py` 中定义清晰的数据契约辅助函数。
2. Scene 支持：
   - `xyz: (N,3)`
   - `scale: (N,3)`
   - `rotation/quaternion: (N,4)`
   - `opacity: (N,1)`
   - `color: (N,3)`
3. Object 额外支持：
   - first-order SH: `(N,12)`
4. 实现 feature transform：
   - scale: softplus inverse/forward 路径清晰
   - opacity: logit clamp `[-10,10]`
   - color: clamp `[0,1]`
   - quaternion: normalize
   - offset: relative voxel center, unbounded
5. 增加最小单元测试。

验收：

- scene/object mock Gaussian 能被标准化、打包、反打包。
- quaternion norm 接近 1。
- opacity/logit/color 范围符合约束。

Commit:

```bash
git add nanochat/gaussian_grid.py tests
git commit -m "feat: define gaussian autoencoder feature contract"
```

执行结果（2026-06-05）：

1. 已在 `nanochat/gaussian_grid.py` 中新增 `GaussianAttributes` 数据契约。
2. 已支持 scene/object 字段标准化：
   - scene: `xyz`、`scale`、`rotation`、`opacity`、`color`
   - object: 额外 `sh: (N,12)`
3. 已实现基础 feature representation：
   - scale 保证 world-space positive size
   - opacity 转为 logit space 并 clamp 到 `[-10,10]`
   - color clamp 到 `[0,1]`
   - quaternion normalize，零范数 fallback 到 identity quaternion
   - offset 由 voxel center 计算，为 unbounded world-space value
4. 已新增 `pack_gaussian_features(...)` / `unpack_gaussian_features(...)`。
5. 已新增本地纯 PyTorch 单元测试：

```bash
conda run -n dl_env python -m pytest tests/test_gaussian_grid.py -q
```

结果：`8 passed`。

### Step 2. 修正 Gaussian voxelization 与 encoder heads

目标：

- 让 `project_gaussians_to_grid` 与论文 Section 3.1 / Appendix C 对齐。

待办：

1. 将 `GaussianEncodingHeads(hidden_dim=32)` 改为按属性维度 `16x` 扩展。
2. 实现 Residual MLP block，保持各属性 embedding 维度。
3. Scene encoder concat 维度：
   - offset 48
   - scale 48
   - rotation 64
   - opacity 16
   - color 48
   - total 224
4. Object encoder concat 维度：
   - scene 224
   - SH 192
   - total 416
5. 保留每 voxel 随机子采样和 mean-pooling。
6. 输出 MinkowskiEngine 需要的 `(batch,x,y,z)` coords helper。

验收：

- scene mock 输入输出 feature dim 为 224。
- object mock 输入输出 feature dim 为 416。
- 多 Gaussian 同 voxel 时子采样数量受 `max_gaussians_per_voxel` 控制。

Commit:

```bash
git add nanochat/gaussian_grid.py tests
git commit -m "feat: implement paper-aligned gaussian voxel encoder heads"
```

执行结果（2026-06-05）：

1. 已将 `GaussianEncodingHeads` 改为 Appendix C 对齐实现：
   - 每个属性 `Linear` 后按输入维度 `16x` 扩展
   - 后接保持维度的 `ResidualMLP`
2. Scene encoder 输出维度已固定为 `224`：
   - offset `48`
   - scale `48`
   - rotation `64`
   - opacity `16`
   - color `48`
3. Object encoder 输出维度已固定为 `416`：
   - scene feature `224`
   - first-order SH `192`
4. 已移除 `project_gaussians_to_grid(...)` 上的 `@torch.no_grad()`，保证 learned encoder heads 可训练。
5. 已保留 voxel 内随机子采样与 mean-pooling。
6. 已新增 `make_minkowski_coords(...)`，输出 `(batch,x,y,z)` int32 坐标。
7. 已同步 `scripts/gsgpt_train_autoencoder.py` 的调用接口：
   - scene 使用 color feature
   - 不再把 SH 当作第 5 个位置参数传入 scene encoder
8. 已新增/扩展本地纯 PyTorch 单元测试：

```bash
conda run -n dl_env python -m pytest tests/test_gaussian_grid.py -q
```

结果：`8 passed`。

### Step 3. 修正 Sparse CNN AutoEncoder 主干

目标：

- 将当前 sparse CNN 骨架改为论文复现主路径。

待办：

1. 将 scene encoder 通道改为：
   - input 224
   - stem 128
   - down1 256
   - down2 512
   - down3 512
   - bottleneck 512
   - latent projection 4
2. 将 object encoder 支持为：
   - input 416
   - 2 个 downsampling stages
   - latent projection 4
3. Decoder 对称支持 scene 3-stage / object 2-stage。
4. UpBlock 保留 occupancy head。
5. Decoder final feature dim 固定为 128，供 Gaussian decoder heads 使用。
6. 删除 `codebook_dim` 直接作为 latent channel 的做法。

验收：

- `latent_sparse.F.shape[-1] == 4`
- scene 输入 0.025m 经过 3 次 stride-2 后 latent voxel size 为 0.20m。
- object 模式只经过 2 次 downsample。

Commit:

```bash
git add nanochat/sparse_autoencoder.py tests
git commit -m "feat: align sparse autoencoder backbone with gsgpt"
```

执行结果（2026-06-05）：

1. 已重构 `nanochat/sparse_autoencoder.py`：
   - 新增 `AutoencoderConfig`
   - 新增 `resolve_autoencoder_config(...)`
   - 新增 `is_minkowski_available(...)` / `require_minkowski(...)` 延迟依赖检查
2. Scene backbone 配置已对齐：
   - input `224`
   - stem `128`
   - encoder `(256,512,512)`
   - bottleneck `512`
   - latent projection `4`
   - decoder `(512,256,128)`
   - decoded feature dim `128`
   - downsample stages `3`
3. Object backbone 配置已对齐：
   - input `416`
   - stem `128`
   - encoder `(256,512)`
   - latent projection `4`
   - decoder `(256,128)`
   - decoded feature dim `128`
   - downsample stages `2`
4. 已删除 `base_channels=32` 通道路径。
5. 已删除 `codebook_dim` 直接作为 sparse latent channel 的做法；当前 sparse latent channel 为 `4`。
6. Step 4 已正式重构 LFQ，Step 3 中的临时 `lfq_to_latent` 回投影已移除。
7. 已同步 `scripts/gsgpt_train_autoencoder.py`：
   - `Sparse3DAutoencoder(mode="scene")`
   - CUDA extension 依赖改为训练开始时检查，本地 import 不再直接失败
8. 已新增本地配置单元测试：

```bash
conda run -n dl_env python -m pytest tests/test_gaussian_grid.py tests/test_sparse_autoencoder_config.py -q
```

结果：`12 passed`。

### Step 4. 重构 LFQ：4-channel latent + 4096 token

目标：

- 将 LFQ 从当前“12 维 latent”改为“4-channel latent 与 4096 token 解耦”。

待办：

1. `LFQ(latent_channels=4, codebook_size=4096)`。
2. 计算 `num_bits = log2(codebook_size) = 12`。
3. 默认工程推断实现：
   - `bit_logits = Linear(4,12)(z)`
   - `bits = sign(bit_logits)` with STE
   - `indices = binary_to_decimal(bits)`
   - `z_q = Linear(12,4)(bits)` 或等价可学习投影
4. 实现 `indices_to_bits(...)` 与 `indices_to_latents(...)`。
5. 实现 LFQ entropy/codebook usage loss。
6. 在注释中标明 bit projection 是 inferred implementation。

验收：

- index 范围为 `[0,4095]`。
- `indices_to_latents(indices).shape[-1] == 4`。
- STE backward 可通过单元测试。
- entropy loss 在单一 token 使用时更高，在均匀 token 使用时更低。

Commit:

```bash
git add nanochat/autoencoder.py nanochat/sparse_autoencoder.py scripts/gsgpt_train_autoencoder.py tests docs/AutoEncoder.md
git commit -m "feat: implement lookup-free quantization for gaussian latents"
```

执行结果（2026-06-05）：

1. 已重构 `nanochat/autoencoder.py` 中的 `LFQ`：
   - `LFQ(latent_channels=4, codebook_size=4096)`
   - `num_bits=12`
   - `to_bits: Linear(4,12)`
   - sign/STE 离散
   - `bits_to_indices(...)`
   - `from_bits: Linear(12,4)`
2. 已实现：
   - `indices_to_bits(...)`
   - `indices_to_latents(...)`
   - `codebook_usage_loss(...)`
   - `entropy_loss(...)`
   - `commitment_loss(...)`
3. 已移除 `nanochat/sparse_autoencoder.py` 中 Step 3 的临时 `lfq_to_latent`。
4. 已同步 `scripts/gsgpt_train_autoencoder.py` 的 LFQ loss 计算，改为调用 `model.lfq.codebook_usage_loss(indices)` 后按 Eq. 1 使用 `softplus(loss + 5)`。
5. 已新增 `tests/test_lfq.py`。

```bash
conda run -n dl_env python -m pytest tests/test_lfq.py tests/test_gaussian_grid.py tests/test_sparse_autoencoder_config.py -q
```

结果：`16 passed`。

### Step 5. 实现论文一致的 Gaussian decoder heads

目标：

- 替换当前 `MinkowskiConvolution(1x1)` 简化 heads。

待办：

1. 对 decoded sparse feature `128` 维建立独立 MLP heads。
2. 每个 head：
   - ResidualMLP 64
   - ResidualMLP 64
   - Linear output
3. Heads:
   - offset `(3)`
   - scale `(3)` + softplus
   - rotation/quaternion `(4)` + normalize
   - opacity `(1)` + sigmoid/logit path 明确
   - color `(3)` for scene
   - SH `(12)` optional for object
4. 初始化 final projection：
   - zero weights
   - reasonable constant biases
5. 训练脚本中位置重建改为 voxel center + offset，移除 `pred_scales[:, :3]` hack。

验收：

- forward 输出字段完整。
- position/scale/rotation/opacity/color/SH shape 正确。
- quaternion norm 接近 1。

Commit:

```bash
git add nanochat/sparse_autoencoder.py scripts/gsgpt_train_autoencoder.py tests docs/AutoEncoder.md
git commit -m "feat: add gaussian decoder heads for autoencoder reconstruction"
```

执行结果（2026-06-05）：

1. 已在 `nanochat/sparse_autoencoder.py` 中新增：
   - `DenseResidualMLP`
   - `GaussianDecoderHead`
   - `GaussianDecoderHeads`
2. 已将临时 `MinkowskiConvolution(1x1)` prediction heads 替换为 Appendix C 风格 MLP heads：
   - input feature dim `128`
   - hidden dim `64`
   - `ResidualMLP(64)`
   - `ResidualMLP(64)`
   - final `Linear`
3. 已实现输出字段：
   - `offset: (N,3)`
   - `scale: (N,3)` + softplus
   - `rotation: (N,4)` + quaternion normalize
   - `opacity: (N,1)` + sigmoid
   - `color: (N,3)` + sigmoid
   - object-only `sh: (N,12)`
4. final projection 已使用 zero weight 初始化，并设置 conservative bias：
   - offset/color/opacity/sh 默认 `0`
   - scale 默认 `-4` 后 softplus
   - rotation 默认 identity quaternion bias
5. `Sparse3DAutoencoder.forward(...)` 现在返回 dict：
   - `quantized_latents`
   - `indices`
   - `pred`
   - `occ_logits`
6. 已同步 `scripts/gsgpt_train_autoencoder.py`：
   - 使用 `pred["offset"]` 进行 `voxel center + offset`
   - 已移除 `pred_scales[:, :3]` 位置 hack
   - scene color 直接来自 `pred["color"]`
7. 已扩展 `tests/test_sparse_autoencoder_config.py` 覆盖 decoder heads。

```bash
conda run -n dl_env python -m pytest tests/test_lfq.py tests/test_gaussian_grid.py tests/test_sparse_autoencoder_config.py -q
```

结果：`18 passed`。

### Step 6. 修正 occupancy supervision 与 pruning 接口

目标：

- 让 decoder upsampling occupancy 与真实 occupancy 对齐，而不是全 1 target。

待办：

1. 从输入 voxel coords 构造各尺度 ground-truth occupancy。
2. 对每个 upsampling stage 的 predicted coords 匹配 target coords。
3. BCE target 为真实 occupied/free。
4. 增加 inference pruning threshold 参数。
5. 训练阶段默认不硬 prune，推理阶段启用 prune。

验收：

- 三个尺度都有 occupancy loss。
- 存在正负样本，不再全 1。
- mock sparse coords 下 occupancy target 可复现。

Commit:

```bash
git add nanochat/sparse_autoencoder.py scripts/gsgpt_train_autoencoder.py tests docs/AutoEncoder.md
git commit -m "feat: supervise decoder occupancy across sparse scales"
```

执行结果（2026-06-05）：

1. 已将 `Sparse3DAutoencoder.dec_final` 重命名为 `feature_refiner`，更准确表达其“最终 decoded feature refinement”的职责。
2. 已在 `nanochat/sparse_autoencoder.py` 中新增 occupancy helper：
   - `downsample_occupancy_coords(...)`
   - `occupancy_targets_for_coords(...)`
   - `occupancy_loss_for_logits(...)`
   - `occupancy_prune_mask(...)`
3. `occupancy_loss_for_logits(...)` 会根据 `downsample_stages` 为 decoder coarse-to-fine occupancy logits 构造多尺度 target：
   - scene 3 stages: factor `4 -> 2 -> 1`
   - object 2 stages: factor `2 -> 1`
4. 已同步 `scripts/gsgpt_train_autoencoder.py`，移除全 1 target，改为基于输入 sparse coords 的真实 occupied/free BCE target。
5. 已新增 inference pruning mask helper，训练阶段不硬 prune。
6. 已扩展本地单元测试：

```bash
conda run -n dl_env python -m pytest tests/test_lfq.py tests/test_gaussian_grid.py tests/test_sparse_autoencoder_config.py -q
```

结果：`22 passed`。

### Step 7. 补全 re-rendering loss 与 camera/chunk masking

目标：

- 使训练监督与论文 Section 4.2 / Appendix C 对齐。

待办：

1. 保留 `lambda_rgb/lambda_perc/lambda_occ/lambda_lfq` 配置。
2. 实现 scene 12 views、object 4 views 的配置切换。
3. 实现 8x candidate camera sampling。
4. 3D-FRONT：基于 depth map 与 chunk boundary 生成 mask。
5. ASE：基于 projected chunk bounding box coverage 采样。
6. RGB/perceptual loss 只聚合有效 chunk mask 区域。
7. 保留无 depth 数据时的 fallback，并在日志中明确提示。

验收：

- 随机采样路径被可见性评分替换。
- full-image loss TODO 被移除。
- 缺少 depth map 时能 fallback，不静默伪装为论文完整路径。

Commit:

```bash
git add scripts/gsgpt_train_autoencoder.py tests/test_gsgpt_train_autoencoder_helpers.py docs/AutoEncoder.md
git commit -m "feat: add chunk-aware rendering losses for autoencoder training"
```

执行结果（2026-06-05）：

1. 已在 `scripts/gsgpt_train_autoencoder.py` 中新增 chunk-aware rendering helper：
   - `chunk_bounds_world(...)`
   - `chunk_bbox_corners(...)`
   - `project_points_to_screen(...)`
   - `projected_chunk_bbox(...)`
   - `score_camera_for_chunk(...)`
   - `sample_cameras_for_chunk(...)`
   - `chunk_mask_for_camera(...)`
   - `masked_l1_loss(...)`
2. Camera sampling 已改为 Appendix C 风格：
   - 每 step 先采样 `8x` 候选相机
   - 用 projected chunk bbox coverage 评分
   - 按可见性分数比例采样最终 views
3. Re-rendering loss 已从 full-image loss 改为 chunk mask loss：
   - RGB 使用 `masked_l1_loss(...)`
   - perceptual loss 输入使用 chunk mask 后的 pred/gt image
4. 3D-FRONT depth mask 当前采用 projected bbox + depth-valid 的保守实现；若数据集提供 depth map，会优先走 `depth` mask。
5. 无 depth 或相机几何不足时会明确 fallback：
   - `projected_bbox`
   - `full_image_fallback`
   - `fallback_unscored`
6. 已新增本地 helper 测试 `tests/test_gsgpt_train_autoencoder_helpers.py`。

```bash
conda run -n dl_env python -m pytest tests/test_lfq.py tests/test_gaussian_grid.py tests/test_sparse_autoencoder_config.py tests/test_gsgpt_train_autoencoder_helpers.py -q
```

结果：`26 passed`。

### Step 8. 训练入口整理与 smoke tests

目标：

- 让 AutoEncoder 可以在最小数据上跑通一小步。

待办：

1. 增加 `--mode scene|object`。
2. 增加 `--smoke-test` 或测试 fixture。
3. 检查 `device_batch_size` 与 `total_batch_size`。
4. 统一 checkpoint 字段：
   - model
   - encoding heads
   - optimizer
   - config
   - step
5. 增加无真实数据时的 mock forward 测试，不触发长训练。
6. 增加 README 或文档中的运行命令。

验收：

```bash
conda activate dl_env
python -m scripts.gsgpt_train_autoencoder --data-root <mini_data> --num-iterations 1 --device-type cuda
pytest tests -q
```

Commit:

```bash
git add scripts/gsgpt_train_autoencoder.py docs/AutoEncoder.md tests
git commit -m "test: add autoencoder smoke training coverage"
```

执行结果（2026-06-05）：

1. 已新增 CLI 参数：
   - `--mode scene|object`
   - `--smoke-test`
   - `--export-latents`
   - `--checkpoint`
2. 已新增 `mode_settings(...)`：
   - scene: 12 views, batch 8, `lambda_rgb=7.5`, `lambda_perc=0.3`
   - object: 4 views, batch 24, `lambda_rgb=12.5`, `lambda_perc=0.1`
3. 已新增 `validate_batch_sizes(...)`，确保 `total_batch_size` 可被 `device_batch_size` 整除。
4. 已新增 `checkpoint_payload(...)`，统一 checkpoint 字段：
   - `step`
   - `model`
   - `encoding_heads`
   - `optimizer`
   - `config`
5. 已新增本地 CPU-safe smoke path：

```bash
conda run -n dl_env python -m scripts.gsgpt_train_autoencoder --smoke-test --mode scene
```

结果会打印 serializer/token shape，不触发 CUDA extension。

### Step 9. 导出 latent grid tokens 给 GPT 阶段

目标：

- AutoEncoder 输出可直接供 `nanochat/serialization.py` 使用。

待办：

1. 添加 encode-only 脚本或训练脚本参数：
   - Gaussian scene/object -> sparse latent coords + LFQ indices
2. 输出字段：
   - latent coords
   - token indices
   - chunk origin
   - voxel size
   - mode scene/object
3. 对接 `GridSerializer.encode(...)`。
4. 保存为可复用 `.pt` 或 `.npz`。

验收：

- 一个 mock/mini scene 可导出 latent token 文件。
- `GridSerializer` 可读入 coords/indices 并生成 interleaved sequence。

Commit:

```bash
git add scripts nanochat docs/AutoEncoder.md tests
git commit -m "feat: export autoencoder latent grids for gpt training"
```

执行结果（2026-06-05）：

1. 已在 `scripts/gsgpt_train_autoencoder.py` 中新增：
   - `build_latent_token_payload(...)`
   - `export_latents(...)`
2. `build_latent_token_payload(...)` 已对接 `GridSerializer.encode(...)` 和 `make_interleaved_sequence(...)`。
3. 导出 payload 包含：
   - `mode`
   - `latent_coords`
   - `indices`
   - `chunk_origin`
   - `voxel_size`
   - `latent_voxel_size`
   - `chunk_size`
   - `codebook_size`
   - `pos_tokens`
   - `feat_tokens`
   - `sequence`
   - `rope_coords`
   - `loss_mask`
4. CLI 导出命令：

```bash
conda run -n dl_env python -m scripts.gsgpt_train_autoencoder --export-latents --mode scene --data-root <data> --checkpoint <ae.pt> --out-dir runs/gsgpt_latents
```

该路径需要 CUDA 环境和已训练 checkpoint。
5. 已扩展 `tests/test_gsgpt_train_autoencoder_helpers.py` 覆盖 smoke、checkpoint payload、latent token payload。

```bash
conda run -n dl_env python -m pytest tests/test_lfq.py tests/test_gaussian_grid.py tests/test_sparse_autoencoder_config.py tests/test_gsgpt_train_autoencoder_helpers.py -q
```

结果：`30 passed`。

---

## 4. 推荐执行顺序

推荐先做 Step 0 到 Step 4，因为这些决定 AutoEncoder 的核心结构。如果这部分没有对齐，后面的 loss、训练和导出都会建立在错误 latent contract 上。

最小可确认里程碑：

1. Step 0：依赖可 import。
2. Step 1-2：Gaussian feature grid 输出 shape 正确。
3. Step 3-4：Sparse CNN + LFQ 输出 `4-channel latent` 和 `0..4095` token。
4. Step 5-6：decoder 输出 Gaussian 属性并有 occupancy BCE。
5. Step 7-8：一小步训练可跑通。
6. Step 9：latent token 可导出给 GPT。

---

## 5. 当前确认点

请确认以下默认选择后再开始代码实现：

1. LFQ 默认采用 `4 -> 12 bits -> 4` 的可学习投影映射，作为论文未公开 bit allocation 的工程推断。
2. Scene 先作为第一目标实现；object/SH 作为同一套接口的配置分支保留。
3. 先做最小可运行闭环，再补完整 camera visibility / depth mask。
4. 依赖安装直接在 `dl_env` 中执行，无法通过常规 pip/conda 安装的包会记录安装命令和失败原因。
