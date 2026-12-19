# Zero-to-SGLang-notes

Zero to SGLang 学习笔记与实践记录

[课程中文目录](https://github.com/datawhalechina/zero-to-sglang/blob/main/README_zh.md)

## 学习进度

| 任务 | 笔记 | 实践代码 | 状态 |
| --- | --- | --- | --- |
| Task1 | [部署第一个 SGLang 服务](Task1/README.md) | [Python 对话客户端](Task1/code/chat.py) | 已完成健康检查和对话验证 |
| Task2 | [推理入门](Task2/README.md) | - | 已完成原理笔记与测试题整理 |
| Task3 | [GPU 入门](Task3/README.md) | - | 已完成 GPU 架构学习报告与核心问题整理 |

## 运行对话示例

按 [Task1 笔记](Task1/README.md) 启动服务并等待模型预热。若从本地电脑访问远程服务器，先按笔记建立 SSH 隧道。然后在装有 `openai` 包的 Python 环境中，从仓库根目录执行以下命令：

```bash
python Task1/code/chat.py "什么是大模型推理？"
```

客户端向本机的 Qwen3-0.6B 服务发送问题。若连接被拒绝，先检查 30000 端口上的服务是否仍在运行。
