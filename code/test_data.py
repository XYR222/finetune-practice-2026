import sys
sys.path.append("e:\\llm1")

from data import get_tokenizer, format_prompt, load_data, preprocess_function, prepare_datasets

MODEL_NAME = "e:\\llm1\\models\\Qwen\\Qwen2___5-0___5B-Instruct"
TRAIN_PATH = "e:\\llm1\\neil-code_dialogsum-test\\train.csv"
VAL_PATH = "e:\\llm1\\neil-code_dialogsum-test\\validation.csv"

def test_tokenizer():
    print("=" * 50)
    print("测试 1: Tokenizer 加载")
    print("=" * 50)
    tokenizer = get_tokenizer(MODEL_NAME)
    print(f"Tokenizer类型：{type(tokenizer)}")
    print(f"Vocab 大小: {len(tokenizer)}")
    print(f"Pad token: {tokenizer.pad_token}")
    print(f"EOS token: {tokenizer.eos_token}")
    print(f"Padding side: {tokenizer.padding_side}")
    
    print("✓ Tokenizer 加载测试通过\n")
    return tokenizer

def test_format_prompt(tokenizer):
    print("=" * 50)
    print("测试 2: 格式化输出")
    print("=" * 50)
    
    dialogue = "#Person1#: Hello! How are you?\n#Person2#: I'm fine, thanks!"
    summary = "Two people greet each other."
    
    formatted = format_prompt(dialogue, summary, tokenizer)
    
    print("格式化后的文本:")
    print("-" * 30)
    print(formatted)
    print("-" * 30)
    
    if "<|im_start|>" in formatted and "<|im_end|>" in formatted:
        print("✓ ChatML 格式正确\n")
    else:
        print("✗ ChatML 格式错误\n")
    
    return formatted

def test_load_data():
    print("=" * 50)
    print("测试 3: 数据加载")
    print("=" * 50)
    
    dataset = load_data(TRAIN_PATH)
    
    print(f"数据集类型: {type(dataset)}")
    print(f"数据集大小: {len(dataset)}")
    print(f"数据集列名: {dataset.column_names}")
    print(f"\n第一条数据:")
    print(f"  ID: {dataset[0]['id']}")
    print(f"  Dialogue (前100字): {dataset[0]['dialogue'][:100]}...")
    print(f"  Summary: {dataset[0]['summary']}")
    
    print("✓ 数据加载测试通过\n")
    return dataset

def test_preprocess(tokenizer):
    print("=" * 50)
    print("测试 4: Tokenize 和 Labels 掩码")
    print("=" * 50)
    
    examples = {
        "dialogue": ["Hello!", "How are you?"],
        "summary": ["Greeting.", "Asking about status."]
    }
    
    result = preprocess_function(examples, tokenizer, max_length=128)
    
    print(f"返回的键: {result.keys()}")
    print(f"input_ids 数量: {len(result['input_ids'])}")
    print(f"第一条 input_ids 长度: {len(result['input_ids'][0])}")
    
    print(f"\n第一条 labels 前 20 个: {result['labels'][0][:20]}")
    
    mask_count = sum(1 for x in result['labels'][0] if x == -100)
    total_count = len(result['labels'][0])
    print(f"labels 中 -100 的数量: {mask_count}/{total_count} ({mask_count/total_count*100:.1f}%)")
    
    if mask_count > 0:
        print("✓ 用户输入掩码已正确应用（assistant 之前为 -100）")
    else:
        print("✗ 用户输入掩码未应用（整个序列都在计算损失）")
    
    decoded = tokenizer.decode(result['input_ids'][0], skip_special_tokens=False)
    print(f"\n解码后文本 (前200字):")
    print(decoded)
    
    print("✓ Tokenize 测试通过\n")

def test_prepare_datasets():
    print("=" * 50)
    print("测试 5: 完整流程")
    print("=" * 50)
    
    train_dataset, val_dataset, tokenizer = prepare_datasets(
        train_path=TRAIN_PATH,
        val_path=VAL_PATH,
        model_name=MODEL_NAME,
        max_length=512
    )
    
    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")
    print(f"训练集列名: {train_dataset.column_names}")
    print(f"训练集第一条数据的键: {train_dataset[0].keys()}")
    
    print(f"\n验证 labels 掩码:")
    labels = train_dataset[0]['labels']
    print(f"labels 前 20 个: {labels[:20]}")
    
    mask_count = sum(1 for x in labels if x == -100)
    total_count = len(labels)
    print(f"labels 中 -100 的数量: {mask_count}/{total_count} ({mask_count/total_count*100:.1f}%)")
    
    if mask_count > 0:
        print("✓ 用户输入掩码正确")
    else:
        print("✗ 用户输入掩码未应用")
    
    print("✓ 完整流程测试通过\n")
    return train_dataset, val_dataset, tokenizer
    
def main():
    tokenizer = test_tokenizer()
    test_format_prompt(tokenizer)
    test_load_data()
    test_preprocess(tokenizer)
    test_prepare_datasets()
if __name__ == "__main__":
    main()