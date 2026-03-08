import sys
sys.path.append("e:\\llm1")

import torch
from model import get_model_and_tokenizer, print_model_info, get_lora_config


def get_device():
    """自动检测设备"""
    return "cuda" if torch.cuda.is_available() else "cpu"


def test_lora_config():
    print("=" * 50)
    print("测试 1: LoRA 配置")
    print("=" * 50)
    
    lora_config = get_lora_config()
    
    print(f"LoRA 秩: {lora_config.r}")
    print(f"LoRA alpha (r): {lora_config.lora_alpha}")
    print(f"LoRA dropout: {lora_config.lora_dropout}")
    print(f"目标模块: {lora_config.target_modules}")
    print(f"任务类型: {lora_config.task_type}")
    
    print("✓ LoRA 配置测试通过\n")


def test_model_loading():
    print("=" * 50)
    print("测试 2: 模型加载")
    print("=" * 50)
    
    device = get_device()
    print(f"使用设备: {device}")
    model, tokenizer = get_model_and_tokenizer(device=device)
    
    print(f"\n模型类型: {type(model)}")
    print(f"Tokenizer 类型: {type(tokenizer)}")
    
    print("✓ 模型加载测试通过\n")
    return model, tokenizer


def test_model_info():
    print("=" * 50)
    print("测试 3: 模型信息")
    print("=" * 50)
    
    device = get_device()
    model, tokenizer = get_model_and_tokenizer(device=device)
    print_model_info(model)
    
    print("✓ 模型信息测试通过\n")


def test_inference():
    print("=" * 50)
    print("测试 4: 简单推理")
    print("=" * 50)
    
    device = get_device()
    model, tokenizer = get_model_and_tokenizer(device=device)
    
    test_text = "Hello, how are you?"
    
    inputs = tokenizer(test_text, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    print(f"输入文本: {test_text}")
    print(f"Input IDs: {inputs['input_ids']}")
    
    with torch.no_grad():
        outputs = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=20,
            do_sample=False
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"生成文本: {generated_text}")
    
    print("✓ 推理测试通过\n")


def main():
    print("\n" + "=" * 50)
    print("开始测试 model.py")
    print("=" * 50 + "\n")
    
    device = get_device()
    print(f"使用设备: {device}\n")
    
    test_lora_config()
    model, tokenizer = test_model_loading()
    test_model_info()
    test_inference()
    print("=" * 50)
    print("所有测试通过!")
    print("=" * 50)


if __name__ == "__main__":
    main()
