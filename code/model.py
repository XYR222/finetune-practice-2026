import torch
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType
from config_cloud import config
from data import get_tokenizer

#实现的功能：加载 tokenizer 用于文本编码 加载基础模型 加载预训练的语言模型 配置 LoRA 将 LoRA 适配器应用到模型 返回模型和 tokenizer 供训练脚本使用。
def load_base_model(model_name: str, device: str = "cpu"):
    """
    加载基础模型
    
    Args:
        model_name: 模型路径
        device: 设备类型，默认使用 CPU
        
    Returns:
        基础模型对象
    """
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=config.model.trust_remote_code,
        dtype=torch.float32,
        device_map=device
    )
    return model


def get_lora_config():
    """
    获取 LoRA 配置
    
    Returns:
        LoRA 配置对象
    """
    lora_config = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.lora_alpha,
        lora_dropout=config.lora.lora_dropout,
        target_modules=config.lora.target_modules,
        bias=config.lora.bias,
        task_type=TaskType.CAUSAL_LM,
    )
    return lora_config


def prepare_model_for_training(model, lora_config):
    """
    准备模型进行训练（应用 LoRA）
    
    Args:
        model: 基础模型
        lora_config: LoRA 配置
        
    Returns:
        应用了 LoRA 的模型
    """
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def get_model_and_tokenizer(device: str = "cpu"):
    """
    整合函数：加载模型和 tokenizer，配置 LoRA
    
    Args:
        device: 设备类型
        
    Returns:
        (model, tokenizer)
    """
    model_name = config.model.model_name_or_path
    
    print(f"加载 tokenizer: {model_name}")
    tokenizer = get_tokenizer(model_name)
    
    print(f"加载基础模型: {model_name}")
    model = load_base_model(model_name, device)
    
    print("配置 LoRA...")
    lora_config = get_lora_config()
    model = prepare_model_for_training(model, lora_config)
    
    print("模型准备完成!")
    return model, tokenizer


def print_model_info(model):
    """
    打印模型信息
    
    Args:
        model: 模型对象
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print(f"可训练参数占比: {100 * trainable_params / total_params:.2f}%")
