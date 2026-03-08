#集中管理各个参数
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class ModelConfig:
    """模型相关配置"""
    model_name_or_path: str = "e:\\llm1\\models\\Qwen\\Qwen2___5-0___5B-Instruct"
    use_flash_attention: bool = False  # CPU 不支持 flash attention
    trust_remote_code: bool = True     # Qwen 需要这个参数

@dataclass
class Lora_Config:
    """LoRA 相关配置"""
    r: int = 8                    # LoRA 秩
    lora_alpha: int = 16          # 缩放因子，通常为 r 的 2 倍
    lora_dropout: float = 0.05    # Dropout 比率
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )                             # 目标模块，包含 Attention 和 MLP 层
    bias: str = "none"            # 是否训练 bias

@dataclass
class TrainingConfig:
    """训练相关配置"""
    output_dir: str = "e:\\llm1\\outputs"    # 模型和检查点的保存目录
    num_train_epochs: int = 3                 #训练轮数，整个数据集遍历几次
    per_device_train_batch_size: int = 1    # CPU 内存有限，设小一点
    per_device_eval_batch_size: int = 1     #每个 GPU/CPU 一次处理的样本数
    gradient_accumulation_steps: int = 8    # 梯度累积8次后更新，模拟更大 batch
    learning_rate: float = 2e-4             # LoRA 常用学习率
    weight_decay: float = 0.01              # 权重衰减，防止过拟合
    warmup_ratio: float = 0.1               # 预热比例，用于平滑学习率变化
    logging_steps: int = 10                 # 每 10 步记录一次日志
    save_steps: int = 500                  # 每 500 步保存一次模型
    eval_steps: int = 500                  # 每 500 步评估一次模型  
    save_total_limit: int = 3               # 最多保存 3 个检查点
    fp16: bool = False                      # CPU 不支持 fp16
    bf16: bool = False                      # CPU 不支持 bf16
    gradient_checkpointing: bool = True     # 节省内存
    optim: str = "adamw_torch"
    
    # wandb 配置
    report_to: str = "none"                 # "wandb" 启用 wandb，"none" 禁用
    wandb_project: str = "qwen-dialogsum"   # wandb 项目名称
    wandb_run_name: str = "lora-finetune"   # wandb 运行名称

@dataclass
class DataConfig:
    """数据相关配置"""
    train_file: str = "e:\\llm1\\neil-code_dialogsum-test\\train.csv"
    val_file: str = "e:\\llm1\\neil-code_dialogsum-test\\validation.csv"
    test_file: str = "e:\\llm1\\neil-code_dialogsum-test\\test.csv"
    max_length: int = 512                   # 最大序列长度

@dataclass
class EvalConfig:
    """评估相关配置"""
    compute_rouge: bool = True              # 是否计算 ROUGE 指标
    rouge_max_new_tokens: int = 128         # 评估时生成的最大 token 数

@dataclass
class Config:
    """主配置类"""
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: Lora_Config = field(default_factory=Lora_Config)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    seed: int = 42                          # 随机种子
    
    def __post_init__(self):
        """初始化后执行的操作"""
        pass

config = Config()  # 创建全局配置实例
def get_config() -> Config:
    """获取配置实例"""
    return Config()