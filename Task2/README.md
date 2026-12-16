# Task2｜推理入门

对应课程：[第 2 章：推理入门](https://datawhalechina.github.io/zero-to-sglang/ch/part1/%E7%AC%AC2%E7%AB%A0_%E6%8E%A8%E7%90%86%E5%85%A5%E9%97%A8.html)

本笔记整理 LLM 推理的核心机制、训练与推理的关系、Prefill/Decode 两阶段特征、Roofline Model 瓶颈分析、真实业务场景挑战及课后测试题复盘。

---

## 1. 推理是什么

LLM 推理（Inference）是指使用**参数已固定**的模型，根据用户输入生成输出序列的过程：

```text
用户输入 → Tokenizer（转为 token ids）→ Embedding → Transformer 前向计算 → 预测下一个 token
                                                                              │
                                                    ←── 自回归循环，直到 EOS 或达到最大长度 ──┘
```

- **核心特点**：不更新权重，只做前向计算；输出不是一次性完成的，而是**逐 token 自回归生成**。
- **能力来源**：模型能力主要来自训练阶段的大规模数据优化，推理阶段负责释放能力，并将真实场景中的延迟、吞吐、对齐等问题反馈给训练侧。

---

## 2. 推理与训练的差异与协作

### 2.1 本质差异

单步数学形式相同，都是在预测条件概率 $P(\text{token}_i \mid \text{token}_1, \dots, \text{token}_{i-1})$，但执行方式和成本结构截然不同：

| 维度 | 训练（Training） | 推理（Inference） |
| --- | --- | --- |
| 目标 | 前向 + 反向传播，更新模型参数 | 仅前向传播，固定参数生成输出 |
| 前文来源 | 标注数据的真实序列（ground-truth） | 用户 Prompt + 模型已生成的 token |
| 并行模式 | 借助 Causal Mask 实现**序列级并行**，一次算完所有位置 loss | **步间串行、步内并行**（每步内部矩阵运算仍高度并行） |
| 关键显存占用 | 参数、梯度、优化器状态、中间激活（用于反向传播） | 模型权重 + 随长度增长的 **KV Cache** |
| 单 token 计算量 | 前向 $2N$ + 反向 $4N$ = $6N$ FLOPs | 仅前向 $2N$ FLOPs |

**成本量级对比（以 8B BF16 模型为例，$N = 8 \times 10^9$）**：

- **训练一次**：按 Scaling Law 数据量 $D \approx 20N = 160\text{B tokens}$，总计算量 $6ND \approx 7.7 \times 10^{21}\text{ FLOPs}$，在 H100（990 TFLOPs 峰值）上理论需约 90 张 GPU 训练 1 天，实际一次投入数十万美元。
- **推理一次**（输入 512 + 输出 128 tokens）：总计算量 $2N \times (512 + 128) \approx 1 \times 10^{13}\text{ FLOPs}$。单次看似极小，但若每天服务 100 万次请求，年度累计成本会超过训练成本——这就是推理优化（降时延、省显存、提吞吐）成为规模化部署核心命题的原因。

### 2.2 协作关系：设计时绑定，运行时协作

1. **推理是训练的组成部分**：验证集评估、后训练 RL（如 PPO 中策略模型先生成回答再由奖励模型打分更新）都依赖推理。
2. **训练决定推理的效率上限**：
   - **架构硬约束**：层数、隐藏维度直接决定权重显存与算力下限（如 70B FP16 仅权重就约 140 GB）。
   - **结构先定**：如 GQA（分组共享 KV 头）必须在训练时确定，训练用标准 MHA 则部署时无法直接切换。
   - **量化兼容**：低比特部署（如 INT8）往往需要在训练阶段引入 QAT（量化感知训练）以减少精度损失。

---

## 3. Prefill 与 Decode

### 3.1 一个 token 的生命周期

1. **请求调度**：调度器（如 SGLang Scheduler）将用户 Prompt 分配到可用 GPU。
2. **Prefill 阶段**：并行处理整段输入 Prompt，完成一次完整前向传播，写入初始 KV Cache，并采样出第 1 个输出 token（决定 **TTFT**，Time to First Token）。
3. **Decode 阶段**：每次只输入刚生成的 1 个 token，读取完整权重与已有 KV Cache，生成下一个 token 并追加其 KV 到缓存，循环直至 EOS 或达到最大长度（决定 **TPOT / ITL**，每 token 生成延迟）。
4. **输出返回**：将 token ID 序列解码为文本返回给用户。

### 3.2 两阶段对比（LLaMA-7B on A100 40GB 实例）

基准配置：$L=32$ 层，$d=4096$，FFN 中间维度 $\frac{8}{3}d \approx 10923$，FP16/BF16（权重约 14 GB），输入长度 $N=3000$ tokens（每 token KV Cache 约 $2 \times 32 \times 4096 \times 2\text{ B} \approx 0.5\text{ MB}$，3000 tokens 约 1.5 GB）。A100 40GB 峰值算力 312 TFLOPS，HBM 带宽 1.6 TB/s。

| 对比维度 | Prefill（一次处理 $N=3000$ tokens） | Decode（生成第 1 个 token，$S=3000$） |
| --- | --- | --- |
| FLOPs 公式 | $L(24Nd^2 + 4N^2d)$ | $L(24d^2 + 4Sd)$ |
| 单步总计算量 | 约 **43.4 TFLOPs**（理论计算 ~0.14 s） | 约 **14.4 GFLOPs**（理论计算 ~0.05 ms） |
| 单步内存流量 | 权重读 14 GB + KV 写 1.5 GB ≈ **15–16 GB** | 权重读 14 GB + KV 读 1.5 GB + KV 写 0.5 MB ≈ **15.5 GB** |
| 理论访存耗时 | ~10 ms（远小于计算耗时） | $15.5\text{ GB} / 1600\text{ GB/s} \approx$ **9.7 ms**（远大于计算耗时） |
| 算术强度（AI） | 高（随 $N$ 增长） | 极低（趋近常数 1） |
| 主要瓶颈 | **计算受限（Compute-bound）倾向**；超长序列下 $4N^2d$ 二次项凸显 | **速度受限于显存带宽（Memory-bound）**；**容量受限于 KV Cache 持续累积** |

- **KV Cache 累积效应**：以 3000 tokens 为起点，每多生成 1000 个 token，单请求 KV Cache 增加约 500 MB（生成 2000 tokens 后从 1.5 GB 涨到 2.5 GB），在大 batch / 长对话下同时挤压显存容量与带宽。

---

## 4. 用 Roofline Model 识别推理瓶颈

### 4.1 核心原理

Roofline Model 将硬件理论上限与工作负载特征放到同一坐标系中：

- **横轴**：算术强度（Arithmetic Intensity, AI）
  $$\text{AI} = \frac{\text{总浮点运算次数 (FLOPs)}}{\text{总 HBM 内存访问量 (Bytes)}}$$
- **纵轴**：实际性能（FLOP/s），不超过硬件峰值算力。
- **拐点（Ridge Point）**：计算能力与内存带宽恰好平衡的临界点：
  $$\text{拐点} = \frac{\text{硬件峰值算力 (FLOP/s)}}{\text{理论 HBM 带宽 (Byte/s)}}$$

判断规则：
- $\text{AI} < \text{拐点}$ → **Memory-bound**（内存受限）：计算单元等数据，实际性能 $\approx \text{AI} \times \text{带宽}$。
- $\text{AI} \ge \text{拐点}$ → **Compute-bound**（计算受限）：内存供给充足，实际性能 $\approx \text{峰值算力}$。

标准分析三步法：**查硬件参数算拐点 → 算目标算子/阶段的 AI → 与拐点对比并选优化策略**。

### 4.2 GEMM 与两阶段 AI 推导

对 BF16 矩阵乘法 $C_{M\times N} = A_{M\times K} \times B_{K\times N}$：
$$\text{FLOPs} = 2MKN, \quad \text{Bytes} = 2(MK + KN + MN) \implies \text{AI} = \frac{MKN}{MK + KN + MN}$$
矩阵规模越大，数据复用率越高，AI 越大。

推到 LLM 推理（batch size = 1，BF16，单层权重 $12d^2$）：
- **Prefill**：
  $$\text{AI}_{\text{prefill}} = \frac{24Nd^2 + 4N^2d}{24d^2 + 4Nd}$$
  AI 随输入长度 $N$ 近似线性增长。
- **Decode**：
  $$\text{AI}_{\text{decode}} = \frac{24d^2 + 4Sd}{24d^2 + 4d + 4Sd} \approx 1$$
  无论 $S$ 多大，AI 都趋近于常数 1。

**A100 40GB + LLaMA-7B 数值验证**：
- 硬件拐点：$\frac{312 \times 10^{12}}{1.6 \times 10^{12}} \approx 195\text{ FLOPs/Byte}$
- Prefill（$N=100$）：$\text{AI}_{\text{prefill}} \approx 100\text{ FLOPs/Byte}$（尚未到 195，但增大序列长度或 batch size 即可推入 compute-bound）
- Decode（$S=100$）：$\text{AI}_{\text{decode}} \approx 1\text{ FLOPs/Byte}$（远低于 195，重度 memory-bound）

### 4.3 对应优化方向

| 阶段 | 瓶颈类型 | 典型优化方向 |
| --- | --- | --- |
| Prefill | 偏计算受限（长序列 Attention 二次项） | 批处理（Batching）、算子融合、Tensor Core / FlashAttention 优化、Prefix Cache 复用 |
| Decode | 强访存受限 + KV Cache 容量压力 | 权重量化（减少权重搬运）、KV Cache 复用与压缩（如 SGLang RadixAttention / KV 量化）、增大 batch 摊薄权重读取、投机解码 |

---

## 5. 实际场景中的推理瓶颈

### 5.1 Agent 协作

1. **工具调用循环开销**：`模型生成 → 工具执行 → 结果返回 → 再次推理` 会触发**重复 Prefill**（系统提示词、工具定义、历史对话反复预填充）和**上下文膨胀**（工具 schema 与返回结果迅速拉长输入）。
2. **跨 Agent 通信成本**：多 Agent 串行协作时，网络延迟与序列化会拉长端到端耗时；上游输出拼入下游输入增加 Prefill 长度，而同卡并发竞争会进一步放大 Decode 排队延迟。

### 5.2 多轮对话

1. **TTFT 随轮次线性增长**：每轮都要带上完整历史上下文（例如每轮新增 200 tokens，Prefill 1000 tokens/s 时，第 1 轮 TTFT ≈ 200 ms，第 10 轮 ≈ 2000 ms）。
2. **KV Cache 显存与带宽双重压力**：长上下文（如 100K tokens）下 KV Cache 占用数十 GB，直接限制最大并发请求数（batch size 下降），进而拖低 GPU 利用率与系统整体吞吐。

---

## 6. 课后测试题整理

### Q1. 训练和推理的区别与联系是什么？

- **区别**：
  - **参数更新**：训练执行前向 + 反向传播更新权重；推理仅做前向传播，权重固定。
  - **计算模式**：训练使用 ground-truth + Causal Mask 实现序列级并行；推理自回归逐 token 生成，表现为步间串行、步内并行。
  - **存储与成本**：训练显存主要在梯度/优化器/激活，单次投入高（$6ND$）；推理显存主要在权重 + KV Cache，单次算力小（$2N(L_{\text{in}}+L_{\text{out}})$）但高频并发下长期总成本更高。
- **联系**：训练塑造能力、决定推理效率上限（架构、GQA、QAT 等在训练期绑定）；推理释放能力，并参与训练期的验证评估与 RL 后训练反馈闭环。

### Q2. 对比 Prefill 与 Decode 的区别与联系，以及各自的性能瓶颈

- **联系**：Prefill 为整个 Prompt 计算并写入初始 KV Cache、产出首个 token；Decode 复用并持续追加该 KV Cache 完成后续自回归生成。
- **区别与瓶颈**：
  - **Prefill**：一次并行处理所有输入 token，权重加载一次复用多次，算术强度高（随 $N$ 增长），在大 batch/较长序列下呈 **compute-bound**，超长上下文时 Attention 的 $O(N^2)$ 计算量成为瓶颈。
  - **Decode**：每次仅处理 1 个新 token，却必须读取完整模型权重 + 全部历史 KV Cache，算术强度约等于 1，呈强 **memory-bound**（速度受限于 HBM 带宽，并发规模受限于 KV Cache 显存容量）。

### Q3. Roofline Model 的意义是什么？

- 它将**硬件理论性能上限**（峰值算力与内存带宽）和**具体计算任务的访存/计算特征**（算术强度 AI）统一在同一张图上，用于快速定位算子或阶段的性能天花板所在。
- **横轴**：算术强度 $\text{AI} = \text{FLOPs}/\text{Bytes}$；**纵轴**：实际性能（FLOP/s）。
- **拐点**：$\text{Peak FLOPs} / \text{HBM Bandwidth}$，将区域分为左侧 memory-bound 和右侧 compute-bound，直接指导应该“提算力/融合”还是“减访存/做量化与缓存复用”。

### Q4. 如何使用 Roofline Model 判断推理瓶颈？（具体场景）

以 **A100 40GB 运行 LLaMA-7B（BF16，batch=1）** 为例：
1. **查硬件参数算拐点**：峰值算力 312 TFLOPS，HBM 带宽 1.6 TB/s，拐点 $\approx 195\text{ FLOPs/Byte}$。
2. **计算工作负载 AI**：
   - Prefill（$N=100$）：$\text{AI}_{\text{prefill}} \approx 100\text{ FLOPs/Byte}$；当 $N$ 增大到 3000 时，43.4 TFLOPs / 15.5 GB $\approx 2800\text{ FLOPs/Byte}$。
   - Decode（$S=100$）：$\text{AI}_{\text{decode}} \approx 1\text{ FLOPs/Byte}$。
3. **对比判断**：Prefill 在长序列或一定 batch 下 $\text{AI} \ge 195$，属于 **compute-bound**；Decode 远小于 195，属于典型的 **memory-bound**，应优先考虑量化、KV Cache 复用与批处理来降低单位 token 访存开销。

### Q5. RAG + LLM（多金融文档知识库 + 长时间多轮交互）的主要性能瓶颈是什么？

1. **Prefill 计算量暴涨与 TTFT 恶化**：每次检索注入大量金融文档片段，再加上不断累积的多轮历史，导致输入序列长度急剧膨胀；若无 Prefix Cache，每轮都要对重复的系统提示、历史对话和相似文档片段重新 Prefill，且长上下文下 Attention 的 $O(N^2)$ 项会进一步拉高首字延迟。
2. **KV Cache 显存容量瓶颈**：超长上下文（检索文档 + 长对话）产生庞大的 KV Cache，迅速占满显存，迫使并发请求数（batch size）大幅下降，整体吞吐受损。
3. **Decode 阶段带宽压力加剧**：在原本就受限于权重读取（memory-bound）的基础上，每生成一个 token 还要扫描海量历史 KV Cache，导致单 token 生成延迟（TPOT）随上下文变长而持续升高。
4. **对应缓解思路**：引入 Prefix Cache / RadixAttention 复用共享前缀（系统提示、固定知识库片段、历史轮次）、对检索结果做重排/摘要控制上下文长度、结合 KV Cache 量化与上下文滑动窗口管理。

---

## 我的理解

这一章把 Task1 部署时调过的参数串起来了：在 Task1 启动 Qwen3-0.6B 时，我们手动限制了 `--mem-fraction-static 0.3`、`--context-length 8192` 和 `--max-running-requests 2`，本质上就是在为 **Decode 阶段的 KV Cache 容量与并发数**留出安全边界。理解了 Prefill（偏计算、决定 TTFT）和 Decode（强访存、受 HBM 带宽与 KV Cache 制约）的 Roofline 差异后，后面学习 SGLang 的 RadixAttention、Continuous Batching 和 PD 分离（Prefill-Decode Disaggregation）就有了清晰的物理直觉。
