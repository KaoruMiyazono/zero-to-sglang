# Task1｜部署第一个 SGLang 服务

对应课程：[Part 0.2：部署你的第一个 SGLang 服务](https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part0/Part0-%E9%83%A8%E7%BD%B2%E4%BD%A0%E7%9A%84%E7%AC%AC%E4%B8%80%E4%B8%AASGLang%E6%9C%8D%E5%8A%A1.md)

本笔记记录实际环境、操作步骤、验证结果和问题复盘。下面的版本和结果来自 2026-12-14 在 Linux GPU 服务器上的实际操作。

## 目标

在独立 Python 环境中启动 Qwen3-0.6B，验证 SGLang 健康接口和 OpenAI 兼容的对话接口，并留下可重复启动的步骤。

## 机器与环境

| 项目 | 实测值 |
| --- | --- |
| 操作系统 | Ubuntu 20.04.2 LTS，glibc 2.31 |
| GPU | NVIDIA GeForce RTX 4090，49,140 MiB |
| 驱动 | 550.127.05；`nvidia-smi` 显示 CUDA Version 12.4 |
| 系统 Python | Python 3.8.8（不用于本项目） |
| 项目环境 | Conda 前缀 `.conda`，Python 3.10.22 |
| SGLang | 0.4.6.post5 |
| PyTorch | 2.6.0+cu124；`torch.cuda.is_available()` 为 True |
| 模型 | Qwen/Qwen3-0.6B，权重约 1.5 GB |

## 版本选择与遇到的问题

课程和示例笔记都面向较新的 Python 与 CUDA 环境，但这台服务器是 Ubuntu 20.04 / glibc 2.31、CUDA 12.4 驱动。尝试安装 SGLang 0.5.19 时，包管理器因可用 wheel 要求 `manylinux_2_34` 而拒绝安装。没有升级共享服务器的系统库或显卡驱动。

改用 Qwen3 部署文档允许的较早 SGLang 版本 `0.4.6.post5`，搭配 PyTorch 2.6.0 的 CUDA 12.4 构建。首次启动又遇到 `compressed-tensors` 新版调用 `transformers.masking_utils`、而 SGLang 锁定的 Transformers 版本没有该模块的问题；将 `compressed-tensors` 固定到 0.9.4 后，服务可以继续启动。

另一处问题来自工作区所在的 NFS：Hugging Face 下载缓存使用文件锁时触发 `OSError: [Errno 37] No locks available`。因此模型下载和运行时编译缓存放在服务器本地 `/tmp/sglang-study-cache`；完整模型权重另存到本工作区的 `models/Qwen3-0.6B`，服务启动时从该本地目录加载。

## 安装记录

Conda 环境位于项目目录，不修改系统 Python：

```bash
conda create -y -p .conda python=3.10 pip
.conda/bin/python -m pip install --upgrade pip uv
.conda/bin/uv pip install --python .conda/bin/python --prerelease=allow 'sglang[all]==0.4.6.post5'
.conda/bin/uv pip install --python .conda/bin/python --no-deps --reinstall 'compressed-tensors==0.9.4'
```

安装后确认：

```text
Python 3.10.22
SGLang 0.4.6.post5
PyTorch 2.6.0+cu124
CUDA available: True
GPU: NVIDIA GeForce RTX 4090
```

## 准备模型并启动服务

先把模型下载到本地目录。模型文件不会提交到 Git：

```bash
mkdir -p models/Qwen3-0.6B /tmp/sglang-study-cache/huggingface
HF_HOME=/tmp/sglang-study-cache/huggingface \
  .conda/bin/hf download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B
```

启动脚本已经放在 `Task1/` 目录中。它只监听服务器本机回环地址，避免直接把推理端口开放到外网：

```bash
cd /path/to/Zero-to-SGLang-notes
./Task1/start-server.sh
```

实际启动参数：

```bash
.conda/bin/python -m sglang.launch_server \
  --model-path models/Qwen3-0.6B \
  --served-model-name Qwen/Qwen3-0.6B \
  --host 127.0.0.1 --port 30000 \
  --mem-fraction-static 0.3 \
  --context-length 8192 \
  --max-running-requests 2 \
  --attention-backend triton \
  --sampling-backend pytorch
```

查看日志：

```bash
tail -f logs/task01-server.log
```

从自己的电脑通过 SSH 隧道访问服务：

```bash
ssh -L 30000:127.0.0.1:30000 -p <SSH_PORT> <SSH_USER>@<SERVER_HOST>
```

隧道建立后，本机客户端访问 `http://127.0.0.1:30000`。停止服务器：

```bash
./Task1/stop-server.sh
```

## 验证结果

服务日志出现 `The server is fired up and ready to roll!`。健康检查返回 HTTP 200：

```bash
curl -i http://127.0.0.1:30000/health
```

实际对话请求返回 HTTP 200，并生成了回答：

```bash
curl -s http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "用一句话介绍一下你自己。"}],
    "max_tokens": 128,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

模型回答：`我是AI助手，致力于帮助用户解决问题和提供支持。`

采用 0.3 静态显存比例、最多 2 个并发请求后，`nvidia-smi` 显示约 15,035 MiB 显存占用；第一次以 0.8 启动时曾预留约 40 GB，随后已重启为较低配置。

## 我的理解

部署检查要逐层进行：依赖能导入，GPU 能被 PyTorch 识别，模型权重完成加载，服务日志报 ready，最后通过真实聊天请求。`/health` 返回成功不能代替生成测试。远程部署还要同时考虑监听地址、缓存所在文件系统和驱动/系统库版本。

## 实验状态

本次实验已通过健康检查和真实对话请求。完成环境安装并准备好本地模型目录后，可运行 `./Task1/start-server.sh` 重启服务；运行 `./Task1/stop-server.sh` 停止服务。服务只监听回环地址，示例 SSH 命令中的服务器地址需替换为自己的连接信息。

## 补充实验｜Python OpenAI 客户端请求（2026-12-14）

按示例代码调用本机 SGLang 服务，未关闭 Qwen3 默认的 thinking：

```python
import openai

client = openai.Client(base_url="http://127.0.0.1:30000/v1", api_key="None")

response = client.chat.completions.create(
    model="Qwen/Qwen3-0.6B",
    messages=[{"role": "user", "content": "列举 3 个国家和它们的首都。"}],
    max_tokens=512,
)
print(response.choices[0].message.content)
```

终端实际输出：

```text
<think>
好的，用户让我列举三个国家及其首都。首先，我需要确保自己正确掌握这些国家和首都的信息。可能用户需要的是比较常见的例子，所以应该选择广为人知的国家，比如中国、美国和日本。不过我要再确认一下，确保没有拼写错误或者信息过时的情况。

接下来，我需要考虑用户可能的背景。可能是学生需要学习国家与首都的关系，或者是在做项目时需要这些信息。用户没有说明具体用途，所以保持回答的普遍性比较好。同时，要确保信息准确，避免错误。比如，中国的首都应该是北京，美国是华盛顿特区，日本是东京，这些都正确。

有没有可能用户需要的是其他国家？比如拉丁美洲的国家，但用户没有特别提到，所以应该只列举常见的三个。另外，用户可能希望答案简洁明了，所以用顿号分隔国家名，符合常规格式。最后检查一下有没有重复或错误，确保信息无误。
</think>

1. **中国** - 首都：北京
2. **美国** - 首都：华盛顿特区
3. **日本** - 首都：东京
```
