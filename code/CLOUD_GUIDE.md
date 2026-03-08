# 云服务器运行指南

## 一、环境准备

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 数据准备
将数据文件放到 `data/` 目录：
```
project/
├── data/
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
├── outputs/          # 自动创建
├── config.py
├── data.py
├── model.py
├── train.py
├── inference.py
├── evaluate.py
└── requirements.txt
```

### 3. 模型准备（可选）
如果网络不好，可以预先下载模型到 `models/` 目录：
```bash
python download_qwen.py
```

---

## 二、运行训练

### 基础训练
```bash
python train.py
```

### 启用 wandb
修改 `config.py`：
```python
report_to: str = "wandb"
```

然后：
```bash
wandb login
python train.py
```

---

## 三、GPU 配置建议

### RTX 3090 (24GB)
```python
per_device_train_batch_size: int = 4
gradient_accumulation_steps: int = 4
bf16: bool = True
fp16: bool = False
```

### RTX 4090 (24GB)
```python
per_device_train_batch_size: int = 8
gradient_accumulation_steps: int = 2
bf16: bool = True
```

### A100 (40GB/80GB)
```python
per_device_train_batch_size: int = 16
gradient_accumulation_steps: int = 1
bf16: bool = True
```

---

## 四、推理测试

### 测试基础模型
```bash
python inference.py
```

### 测试微调后的模型
```bash
python inference.py ./outputs
```

---

## 五、常见问题

### 1. CUDA Out of Memory
- 减小 `per_device_train_batch_size`
- 增大 `gradient_accumulation_steps`
- 启用 `gradient_checkpointing: True`

### 2. 模型下载慢
使用镜像：
```bash
export HF_ENDPOINT=https://hf-mirror.com
```

### 3. 路径问题
确保使用 `config_cloud.py`，它会自动处理路径。

---

## 六、训练时间预估

| GPU | 预计时间 |
|-----|----------|
| RTX 3090 | 20-40 分钟 |
| RTX 4090 | 10-20 分钟 |
| A100 | 5-10 分钟 |

---

## 七、输出文件

训练完成后，`outputs/` 目录包含：
```
outputs/
├── adapter_config.json
├── adapter_model.safetensors
├── tokenizer.json
├── tokenizer_config.json
└── checkpoint-xxx/      # 检查点
```
