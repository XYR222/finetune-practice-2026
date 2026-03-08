import os
from dataclasses import dataclass, field
from typing import List, Optional


def get_project_root():
    """获取项目根目录"""
    return os.path.dirname(os.path.abspath(__file__))


def get_model_path():
    """获取模型路径，支持本地和 HuggingFace Hub"""
    local_path = os.path.join(get_project_root(), "models", "Qwen", "Qwen2.5-0.5B-Instruct")
    if os.path.exists(local_path):
        return local_path
    return "Qwen/Qwen2.5-0.5B-Instruct"


def get_data_path(filename: str) -> str:
    """获取数据文件路径"""
    return os.path.join(get_project_root(), "data", filename)


def get_output_path() -> str:
    """获取输出目录路径"""
    return os.path.join(get_project_root(), "outputs")


@dataclass
class ModelConfig:
    """模型相关配置"""
    model_name_or_path: str = field(default_factory=get_model_path)
    use_flash_attention: bool = True
    trust_remote_code: bool = True

@dataclass
class Lora_Config:
    """LoRA 相关配置"""
    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    bias: str = "none"

@dataclass
class TrainingConfig:
    """训练相关配置"""
    output_dir: str = field(default_factory=get_output_path)
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    save_total_limit: int = 3
    fp16: bool = False
    bf16: bool = True
    gradient_checkpointing: bool = True
    optim: str = "adamw_torch"
    
    report_to: str = "wandb"
    wandb_project: str = "qwen-dialogsum"
    wandb_run_name: str = "lora-finetune"

@dataclass
class DataConfig:
    """数据相关配置"""
    train_file: str = field(default_factory=lambda: get_data_path("train.csv"))
    val_file: str = field(default_factory=lambda: get_data_path("validation.csv"))
    test_file: str = field(default_factory=lambda: get_data_path("test.csv"))
    max_length: int = 512

@dataclass
class EvalConfig:
    """评估相关配置"""
    compute_rouge: bool = True
    rouge_max_new_tokens: int = 128

@dataclass
class Config:
    """主配置类"""
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: Lora_Config = field(default_factory=Lora_Config)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    seed: int = 42

config = Config()

def get_config() -> Config:
    """获取配置实例"""
    return Config()
