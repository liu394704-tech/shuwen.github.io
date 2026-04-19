# Assignment 4 Colab 使用说明（PairRM + DPO）

这个仓库里已经准备好了可直接运行的脚本：`assignment4_colab.py`。  
你只需要在 Colab 按下面步骤执行，即可完成作业要求并拿到两个 Hugging Face 链接。

## 1) Colab 环境准备

建议：
- Runtime: **GPU**（最好 A100/L4）
- Python: 3.10+

在 Colab 第一个 cell 运行：

```bash
!pip -q install -U pip
!pip -q install -U torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
!pip -q install -U transformers datasets accelerate peft trl bitsandbytes llm-blender huggingface_hub pandas
```

## 2) 上传脚本到 Colab

把本仓库里的 `assignment4_colab.py` 上传到 Colab（或直接粘贴内容到一个 `.py` 文件）。

## 3) 配置 Hugging Face Token

在新 cell 执行（替换成你的 token）：

```python
import os
os.environ["HF_TOKEN"] = "hf_xxxxxxxxxxxxxxxxx"
```

确保你的 token 有写权限（write），因为需要：
- push 偏好数据集到 datasets hub
- push DPO adapter 到 model hub

## 4) 运行作业脚本

```bash
!python assignment4_colab.py
```

脚本会自动完成：

1. 从 `GAIR/lima` 抽取指令，随机采样 50 条训练指令 + 10 条未见评估指令  
2. 使用 `Qwen/Qwen2.5-7B-Instruct`（含正确 chat template）对每条训练指令生成 5 个回复  
3. 使用 `llm-blender/PairRM` 做排序，构建 `prompt/chosen/rejected` 偏好数据集  
4. 将偏好数据集 push 到 Hugging Face  
5. 使用 DPO + LoRA 对 Qwen2.5-7B-Instruct 微调  
6. 用 10 条未见指令分别让原模型与 DPO 模型生成回复  
7. 构建并 `print` pandas dataframe（三列：instruction / original / dpo）  
8. 将 DPO adapter push 到 Hugging Face

## 5) 你要提交什么

运行完成后终端会输出：

- `Preference dataset link: https://huggingface.co/datasets/...`
- `DPO adapter link: https://huggingface.co/...`

把这两个链接粘贴到作业提交处即可。

---

## 常见问题

1. **显存不足（OOM）**
   - 降低 `max_new_tokens`（例如 256 -> 128）
   - 减少 `responses_per_instruction`（作业要求是 5，不建议改）
   - 使用更高显存 GPU（A100/L4）

2. **训练太慢**
   - 保持 batch size=1 + gradient accumulation（脚本已设置）
   - 避免同时运行太多后台任务

3. **push 失败（权限问题）**
   - 检查 `HF_TOKEN` 是否是 write token
   - 检查账号是否登录成功（脚本会打印用户名）
