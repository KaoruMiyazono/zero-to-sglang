# Task3｜GPU 入门

对应课程：[第 3 章：GPU 入门](https://zero-to-sglang.datawhale.cc/ch/part1/%E7%AC%AC3%E7%AB%A0_GPU%E5%85%A5%E9%97%A8.html)

本学习报告梳理 GPU 硬件架构、SIMT 执行模型、多级内存层次以及 LLM 推理在 GPU 上的执行流程，并针对学习过程中提炼出的 **GPU 相关核心问题**与课后测试题进行逐一解答。

---

## 1. GPU 架构基础与 CPU/GPU 差异

### 1.1 GPU 演进脉络

- **图形渲染起源**：3D 图形由大量三角形构成，只需存储顶点坐标，中间像素通过大量简单的乘加运算实时计算。CPU 擅长复杂逻辑但逐个算太慢，由此催生了大规模并行计算单元 GPU。
- **关键节点**：1999 年 NVIDIA 发布 GeForce 256 首次提出 GPU（硬件 T&L）；2006 年 G80 架构引入统一渲染架构与 **CUDA**，开启通用计算（GPGPU）；2012 年 AlexNet 用 GPU 训练引爆深度学习时代。

### 1.2 CPU 与 GPU 的设计哲学对比

| 维度 | CPU | GPU（以 A100 为例） |
| --- | --- | --- |
| 优化目标 | **最小化单任务延迟（Low Latency）** | **最大化整体吞吐量（High Throughput）** |
| 晶体管分配 | 大部分用于控制逻辑（分支预测、乱序执行）和大容量缓存 | 绝大部分用于算术逻辑单元（ALU），控制逻辑占比极小 |
| 核心规模 | 少而强（4–64 核） | 多而简（A100 含 6,912 个 FP32 CUDA 核心 + 432 个 Tensor Core） |
| 延迟处理 | 靠多级大缓存和复杂预测尽量降低延迟 | 靠海量线程/Warp 零开销切换**隐藏访存延迟** |
| 擅长场景 | 复杂控制流、分支判断、任务调度 | 大规模同质并行运算（矩阵乘法 GEMM 等） |

> 实际推理系统中 CPU 与 GPU 协同工作：CPU 负责分词、请求调度与下发 Kernel 启动指令，GPU 负责核心张量计算。

---

## 2. A100 硬件构成与层次拓扑

以 **NVIDIA A100 PCIe 80GB**（Ampere 架构，7nm 工艺，542 亿晶体管，826 mm²，300W 被动散热）为例：

### 2.1 四级层次拓扑（GA100 裸片 → A100 产品）

完整 GA100 设计包含 **8 个 GPC、128 个 SM**；因大芯片制造良率分拣，A100 PCIe 80GB 屏蔽了 1 个 GPC 和另外 2 个 TPC，实际启用 **108 个 SM**：

```text
A100 (7 GPC)
 └── GPC（图形处理簇，每 GPC 含 7~8 个 TPC）
      └── TPC（纹理处理簇，共 54 个，每 TPC 含 2 个 SM）
           └── SM（流式多处理器，共 108 个）
                ├── 64 个 FP32 CUDA Core + 64 个 INT32 CUDA Core（全卡 6,912 个 FP32）
                ├── 4 个第 3 代 Tensor Core（全卡 432 个，支持 FP64 与 2:4 结构化稀疏）
                ├── 4 个 Warp 调度器（4 条独立指令流水线）
                ├── 192 KB L1 Cache / Shared Memory（共享内存最高可配 164 KB）
                └── 256 KB Register File（寄存器文件）
```

### 2.2 第三代 Tensor Core 算力（稠密 vs 2:4 结构化稀疏）

Tensor Core 是专为**矩阵乘加（MMA）**设计的硬件单元，采用 Warp 级编程模型（32 线程协同加载数据到寄存器执行矩阵乘加）。**2:4 结构化稀疏**要求权重每连续 4 个元素中至少有 2 个为 0，硬件跳过零值计算使算力翻倍：

| 精度 | 稠密性能 | 2:4 稀疏性能 | 主要用途 |
| --- | --- | --- | --- |
| INT8 | 624 TOPS | 1,248 TOPS | AI 低比特推理 |
| FP16 / BF16 | 312 TFLOPS | 624 TFLOPS | 深度学习训练与推理主力 |
| TF32 | 156 TFLOPS | 312 TFLOPS | FP32 范围 + FP16 尾数，FP32 累加 |
| FP64 | 19.5 TFLOPS | 19.5 TFLOPS（不支持稀疏） | 科学计算 |

---

## 3. GPU 执行模型（SIMT 与三级调度）

### 3.1 Block → Warp → Thread 三级粒度

- **Block（线程块）**：程序员定义的线程组，由调度器整体映射到 **1 个 SM** 上执行（不能跨 SM 拆分），Block 内线程共享该 SM 的 Shared Memory 并可同步。
- **Warp（线程束）**：**32 个连续线程**组成的固定小组，是 **SM 调度的最小单元**。A100 单个 SM 最多驻留 64 个活跃 Warp，4 个 Warp 调度器每个管理 16 个 Warp，每个时钟周期可同时发射 4 条指令。
- **Thread（线程）**：最细粒度执行单元，每个线程执行同一份 Kernel 代码但通过 `threadIdx` 处理不同数据，拥有私有寄存器（每线程最多 255 个）。

### 3.2 SIMT 与 Warp Divergence

| 特性 | SIMT（GPU） | SIMD（如 CPU AVX） |
| --- | --- | --- |
| 执行粒度 | 多线程（各自独立指令地址计数器与寄存器状态） | 向量通道（共享单一指令地址） |
| 分支处理 | 支持线程级 `if/else` 分支 | 通道统一执行，分支困难 |
| 硬件实现 | 硬件调度器动态管理线程掩码（Mask） | 编译器打包为向量指令 |

- **Warp Divergence（线程束分化）**：若同一 Warp 内 32 个线程遇到 `if/else` 走向不同分支，SM 只能用掩码屏蔽另一部分线程、**串行依次执行各分支路径**，导致性能明显下降。优化 SIMT 程序应尽量避免同一 Warp 内的分支分化。

---

## 4. GPU 多级内存层次

物理距离决定通信延迟（片上远快于片外），而芯片面积限制了高速存储的容量，因此 GPU 采用四级分层结构：

| 层级 | 物理位置 | A100 容量 | 带宽 / 延迟 | 控制方式 | 可见性 | 典型用途 |
| --- | --- | --- | --- | --- | --- | --- |
| **Global Memory** | 芯片外 HBM2e 堆栈 | 80 GB | ~2 TB/s，~290 周期 | 手动（`cudaMalloc`） | 所有线程 | 权重、KV Cache、激活、输入输出 |
| **L2 Cache** | 芯片内（全局共享） | 40 MB | ~5 TB/s，~200 周期 | 硬件自动 | 所有 SM | 缓存热点权重、SM 间数据枢纽 |
| **L1 / Shared Memory** | SM 内部 | 192 KB/SM（共享内存最高 164 KB） | L1 ~33 周期；Shared 读/写 ~23/19 周期 | L1 自动；Shared 显式（`__shared__`） | 本 SM / 本 Block | 矩阵分块（Tiling）数据复用与块内通信 |
| **Register File** | SM 内部（紧邻计算单元） | 256 KB/SM | 零延迟 | 编译器自动 | 线程私有 | 线程局部变量与临时结果（用量越小，可驻留 Warp 越多） |

**与 CPU 内存系统的本质区别**：CPU 缓存全自动管理、追求极低延迟；GPU 提供可编程的 Shared Memory 与每线程 255 个寄存器，允许通过分块复用和 Warp 切换来容忍高延迟、追求极致吞吐。

---

## 5. LLM 推理在 GPU 上的执行流程

### 5.1 为什么 LLM 推理离不开 GPU

1. **海量矩阵运算**：QKV 投影、$QK^\top$、注意力加权、FFN 本质都是大规模乘加运算，高度契合 CUDA Core 与 Tensor Core。
2. **极高显存带宽**：70B FP16 权重约 140 GB，Decode 每生成一个 token 都要搬运权重，HBM ~2 TB/s 带宽远超 CPU 主存。
3. **吞吐量掩盖延迟**：大批量 token/请求并行 + Warp 切换，把 HBM 访存延迟隐藏在调度中。
4. **成熟软件生态**：CUDA、cuDNN、FlashAttention、PagedAttention 等针对 GPU 内存层次深度优化。

### 5.2 两阶段在 GPU 上的计算特征对比

| 阶段 | 核心任务 | 计算类型 | GPU 核心瓶颈 | 典型优化 |
| --- | --- | --- | --- | --- |
| **Prefill** | 并行处理完整 Prompt | 批量矩阵乘法（**GEMM**），计算密集型 | **Tensor Core 算力** | 最大化并行度、算子融合、FlashAttention、Prefix Cache |
| **Decode** | 逐 token 自回归生成 | 矩阵-向量乘法（**GEMV**），访存密集型 | **HBM 显存带宽**与 KV Cache 容量 | KV Cache 复用/量化、权重量化、Continuous Batching |

---

## 6. 核心问题精炼与解答（GPU 硬件与执行专题）

> 从学习问题清单中提炼出与本章直接相关的 6 个 GPU 核心问题并整理解答：

### Q1. GPU 核心和 HBM 分别是什么？

- **GPU 核心（GPU Die / 裸片）**：指封装中央那块硅芯片（如 GA100，含 542 亿晶体管、826 mm²），内部集成所有计算与片上存储资源（GPC/TPC/SM、CUDA Core、Tensor Core、L2 Cache 及控制调度单元）。
- **HBM（High Bandwidth Memory，高带宽显存）**：位于 GPU 裸片旁边的多层 3D 堆叠 DRAM 显存堆栈（A100 80GB 使用 HBM2e）。它与 GPU 裸片通过同一封装内的**硅中介层（Silicon Interposer）**超宽位宽直连，提供约 2 TB/s 的超高带宽（远高于传统 GDDR 或 CPU DDR 内存），对应编程视角中的**全局内存（Global Memory）**。

### Q2. PCB 是什么？

- **PCB（Printed Circuit Board，印刷电路板）**是承载整张显卡硬件的电路基板（即拆掉散热器后看到的整块板卡）。
- 以 A100 PCIe 80GB 为例，PCB 正面中央通过金属加固框固定着 GPU 裸片 + HBM 封装，外围布置供电电路（VRM/电感/电容），下沿是连接主机主板的 **PCIe 4.0 x16 金手指**，上沿是用于多卡高速直连的 **NVLink 桥接接口**（数据中心计算卡无显示输出接口）。

### Q3. GA100（Ampere 架构）核心架构图中的各个模块分别代表什么、怎么协作？

| 模块 | 全称 / 含义 | 职责与协作方式 |
| --- | --- | --- |
| **GigaThread Engine** | 全局线程块调度引擎 | GPU 顶层“总调度官”，接收来自 CPU 的 Kernel 启动任务，将 Grid 中的各个 Thread Block 分发到空闲 SM 上执行，并在 Block 完成后继续调度下一批。 |
| **GPC** | Graphics Processing Cluster（图形处理簇） | 顶层计算分区（完整 GA100 有 8 个，A100 启用 7 个），每个 GPC 内部聚合多个 TPC。 |
| **TPC** | Texture Processing Cluster（纹理处理簇） | 中间层计算单元（A100 共 54 个），每个 TPC 包含 2 个 SM。 |
| **SM** | Streaming Multiprocessor（流式多处理器） | 独立调度与执行的基本硬件单元（A100 共 108 个），负责将分配到的 Block 拆成 Warp 派发给内部的 CUDA Core / Tensor Core 执行。 |
| **L2 Cache** | 片上二级缓存（40 MB） | 所有 SM 共享的数据总枢纽：所有 SM 访问 HBM 都必须经过 L2，负责缓存热点数据（如权重）并支持跨 SM 数据交换与一致性。 |
| **HBM2 / HBM2e** | 高带宽显存堆栈 | 片外全局内存（80 GB），存放模型权重、KV Cache、激活等大数据，通过片上边缘的 HBM PHY 接口与 L2 Cache 通信。 |
| **NVLink** | NVIDIA 高速卡间互连总线 | 绕过 PCIe 瓶颈，直接连接多张 GPU 的高速通道，用于多卡张量并行（TP）、流水线并行（PP）时的梯度/激活通信。 |

**协作链路**：CPU 通过 PCIe 下发 Kernel 和输入数据 → **HBM** 存数据 → **GigaThread** 将 Block 派发给各 **GPC → TPC → SM** → SM 经 **L2 Cache** 从 **HBM** 拉取数据计算并写回 → 多卡协作时通过 **NVLink** 直接交换张量。

### Q4. “CUDA 核心执行通用运算”中的“通用运算”具体是指什么？

- **Tensor Core** 是专用加速器，只做一种事：高吞吐的**矩阵乘加（MMA，如 $D = A \times B + C$）**。
- **CUDA Core（FP32 / INT32 / FP64 标量计算单元）**负责除此之外几乎所有的**逐元素（element-wise）、标量与控制类运算**，在 LLM 推理中具体包括：
  - **非线性激活函数**：SiLU、GELU、ReLU 等；
  - **归一化与概率计算**：RMSNorm / LayerNorm（均值、方差、开方、除法）、Softmax（指数、求和、归一化）；
  - **位置编码与掩码**：RoPE 旋转变换、Causal Mask；
  - **辅助与控制运算**：整数索引/地址计算（INT32）、数据搬运/类型转换、采样逻辑（Top-k / Top-p / 温度缩放）以及条件判断。

### Q5. SM 流式多处理器的执行流程是怎样的？Block、Warp、Thread 三层粒度分别是什么含义？

- **三层粒度含义**：
  - **Block（线程块）**：逻辑上的线程集合，整体绑定到 **1 个 SM**，共享该 SM 的 Shared Memory 和同步屏障（`__syncthreads`）。
  - **Warp（线程束）**：SM 将 Block 内线程按连续 `threadIdx` 每 **32 个一组**切分出的调度最小单位，步调一致地执行同一条指令（SIMT）。
  - **Thread（线程）**：单个执行单元，拥有私有寄存器，根据自身 ID 处理具体某一个或几个数据元素。
- **SM 执行流程**：
  1. GigaThread 将 Block 分配给有足够寄存器/共享内存余量的 SM；
  2. SM 将 Block 拆分为若干 32 线程的 Warp（A100 每 SM 最多驻留 64 个活跃 Warp，由 4 个 Warp 调度器各管 16 个）；
  3. 每个时钟周期，Warp 调度器从就绪 Warp 中选取指令，通过 4 条独立流水线广播给 Warp 内 32 个线程，派发到 CUDA Core 或 Tensor Core 执行；
  4. 若某 Warp 因等待 HBM 访存而停顿，调度器**零开销切换**到其他已就绪的 Warp 继续发射指令，以此隐藏访存延迟，直到 Block 内所有 Warp 执行完毕。

### Q6. 当一个 SM 收到分配给它的 Block 后，数据是如何在 HBM、共享内存、寄存器、CUDA/Tensor Core 之间流动并写回的？

以典型的矩阵分块乘法（Tiling GEMM，$C = A \times B$）为例，完整数据流如下：

```text
HBM (Global Memory) ──(经 L2 Cache 批量加载分块 Tile)──▶ Shared Memory (SM 片上)
                                                               │
                                                  (各线程按分工加载到私有寄存器)
                                                               ▼
HBM (Global Memory) ◀──(经 Shared Memory / L2 写回)─── Register File ⇄ CUDA / Tensor Core
```

1. **HBM → Shared Memory**：Block 内线程协作，把当前计算所需的输入矩阵小块（Tile）从慢速全局内存（经 L2 Cache）批量加载到 SM 内部的 **Shared Memory**（延迟从 ~290 周期降到 ~23 周期），供 Block 内所有线程反复复用，大幅减少重复访问 HBM。
2. **Shared Memory → Register File**：每个 Thread 从 Shared Memory 中读取自己负责计算的那一小部分元素，存入速度最快的线程私有 **Register（寄存器）**。
3. **Register ⇄ CUDA Core / Tensor Core**：计算单元直接从寄存器取操作数执行乘加运算，并把中间累加结果暂存在寄存器中（零延迟）。
4. **Register → (Shared Memory) → HBM**：所有分块累加完成后，线程将最终结果从寄存器（或经 Shared Memory 合并整理后）写回全局内存 **HBM**，完成该输出 Tile 的计算。

---

## 7. 课后测试题整理

### 1. LLM 推理的几个阶段分别是什么，各自有什么特点，为什么 GPU 成为 LLM 推理的主要工具？

- **三个阶段**：
  - **预处理**：CPU 完成分词（Tokenization），将 token IDs 经 PCIe 传入 GPU 并下发 Kernel 启动指令。
  - **Prefill（预填充）**：一次性并行处理全部 Prompt，以批量矩阵乘法（GEMM）为主，计算密集型，算术强度高，产出初始 KV Cache 和首个 token。
  - **Decode（解码）**：自回归逐 token 生成，以矩阵-向量乘法（GEMV）为主，访存密集型，每步需读取全部权重和不断增长的 KV Cache。
- **为什么离不开 GPU**：LLM 推理同时具备大规模并行矩阵计算与超高显存带宽需求。GPU 拥有数千 CUDA Core 与专用 Tensor Core、~2 TB/s 的 HBM 带宽、通过海量 Warp 切换隐藏延迟的吞吐型架构，以及 CUDA / FlashAttention / PagedAttention 等成熟软硬件生态。

### 2. 请简述 CPU 与 GPU 在架构设计上的本质区别，并说明为何 GPU 适合深度学习中的矩阵运算。

- **本质区别**：CPU 为**低延迟、复杂逻辑**设计，芯片面积大量投入控制单元（分支预测、乱序执行）和大缓存，核数少但单核极强；GPU 为**高吞吐、大规模并行**设计，控制逻辑精简，绝大部分芯片面积投入大量简单 ALU（CUDA Core / Tensor Core），靠海量线程并行与 Warp 切换隐藏延迟。
- **契合矩阵运算的原因**：矩阵乘法（以及神经网络中的线性层、注意力计算）本质是海量结构规整、无复杂分支、高度可并行的简单乘加运算；GPU 的 SIMT 模型、Shared Memory 分块复用以及专用 Tensor Core（MMA）能将这种计算效率提升数个数量级。

### 3. 描述 LLM 推理的 Prefill 和 Decode 两个阶段在计算类型、瓶颈资源以及典型优化手段上的不同。

- **Prefill**：
  - 计算类型：批量矩阵乘法（GEMM），计算密集型（Compute-bound）。
  - 瓶颈资源：GPU **Tensor Core 算力**（超长序列下伴随 $O(N^2)$ 注意力计算压力）。
  - 典型优化：最大化并行度、算子融合、FlashAttention（利用 Shared Memory Tiling 减少 HBM 读写）、Prefix Cache / RadixAttention 避免重复预填充。
- **Decode**：
  - 计算类型：矩阵-向量乘法（GEMV），访存密集型（Memory-bound）。
  - 瓶颈资源：**HBM 显存带宽**（每 token 都要搬全量权重 + KV Cache）与 **HBM 显存容量**（KV Cache 持续增长限制并发）。
  - 典型优化：KV Cache 复用与压缩、权重量化（降低每步搬运字节数）、Continuous Batching（提高单次权重读取的复用率）、PagedAttention（减少显存碎片）。

---

## 我的理解

这一章把前两章的“上层现象”落到了**硅片上的物理约束**：为什么第 2 章里 Roofline 算出来 Decode 严重 memory-bound？因为 HBM 物理上在 GPU 裸片之外，访问一次要 ~290 周期，而 SM 内部的寄存器和共享内存只要 ~20 周期。像 FlashAttention 做的事情，本质就是把注意力计算塞进 SM 的 Shared Memory 里做分块（Tiling），避免把庞大的中间注意力矩阵反复写回 HBM；而 Continuous Batching 则是把多个请求的 Decode 凑成更大的矩阵，尽量让一次昂贵的 HBM 权重读取服务更多 token。理解了 `HBM → L2 → Shared Memory → Register → Tensor Core` 这条数据链路，后面读 SGLang 源码里的算子和调度设计会清晰很多。
