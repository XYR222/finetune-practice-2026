import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from config_cloud import config
from data import get_tokenizer, format_prompt
from datasets import load_dataset

def load_model_for_inference(model_path: str = None, device: str = "cpu"):
    """
    加载基础模型 + LoRA 适配器用于推理
    
    Args:
        model_path: LoRA 适配器路径（如果为 None，加载基础模型）
        device: 设备类型
        
    Returns:
        (model, tokenizer)
    """
    base_model_path = config.model.model_name_or_path
    
    print(f"加载 tokenizer: {base_model_path}")
    tokenizer = get_tokenizer(base_model_path)
    
    print(f"加载基础模型: {base_model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        trust_remote_code=config.model.trust_remote_code,
        dtype=torch.float32,
        device_map=device
    )
    
    if model_path is not None:
        print(f"加载 LoRA 适配器: {model_path}")
        model = PeftModel.from_pretrained(model, model_path)
    
    model.eval()
    
    return model, tokenizer

def generate_summary(model, tokenizer, dialogue: str, max_new_tokens: int = 128, device: str = "cpu"):
    """
    生成摘要
    
    Args:
        model: 加载的模型
        tokenizer: tokenizer 对象
        dialogue: 对话内容
        max_new_tokens: 生成的最大 token数
        device: 设备类型
        
    Returns:
        摘要文本
    """
    prompt = format_prompt(dialogue=dialogue, summary=None, tokenizer=tokenizer)
    
    inputs = tokenizer(prompt, return_tensors="pt", padding=True)
    input_length = inputs["input_ids"].shape[1]
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    generated_ids = outputs[0][input_length:]
    summary = tokenizer.decode(generated_ids, skip_special_tokens=True)
    
    if "<|im_end|>" in summary:
        summary = summary.split("<|im_end|>")[0]
    
    return summary.strip()

def test_on_examples(model_path: str = None, num_examples: int = 5):
    """
    测试模型在示例上的摘要生成能力
    
    Args:
        model_path: LoRA 适配器路径（如果为 None，加载基础模型）
        num_examples: 测试示例数量
        
    Returns:
        None
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model_for_inference(model_path, device)
    print(f"\n加载测试数据: {config.data.test_file}")
    test_dataset = load_dataset("csv", data_files=config.data.test_file, split="train")

    print(f"\n测试 {num_examples} 个样本:")
    print("=" * 60)

    for i in range(min(num_examples, len(test_dataset))):
        dialogue = test_dataset[i]["dialogue"]
        reference_summary = test_dataset[i]["summary"]
        
        generated_summary = generate_summary(model, tokenizer, dialogue, device=device)
        
        print(f"\n样本 {i + 1}:")
        print(f"对话: {dialogue[:100]}...")
        print(f"参考摘要: {reference_summary}")
        print(f"生成摘要: {generated_summary}")
        print("-" * 60)

def main():
    """
    主函数
    """
    print("\n" + "=" * 60)
    print("推理测试")
    print("=" * 60)
    
    import sys
    model_path = None
    
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
        print(f"使用 LoRA 适配器: {model_path}")
    else:
        print("未指定 LoRA 适配器，使用基础模型")
    
    test_on_examples(model_path=model_path, num_examples=5)


if __name__ == "__main__":
    main()