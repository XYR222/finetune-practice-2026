from config_cloud import config
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, PreTrainedTokenizer
from typing import Optional


def get_tokenizer(model_name: str) -> PreTrainedTokenizer:
    """
    加载并配置 tokenizer
    
    Args:
        model_name: 模型名称或路径
        
    Returns:
        配置好的 tokenizer
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer

def format_prompt(dialogue: str, summary: str = None, tokenizer: PreTrainedTokenizer = None) -> str:
    """
    使用 tokenizer.apply_chat_template 格式化数据
    
    Args:
        dialogue: 对话内容
        summary: 摘要内容（训练时提供，推理时为 None）
        tokenizer: tokenizer 对象
        
    Returns:
        格式化后的文本
    """
    messages = [
        {"role": "system", 
        "content": "You are a helpful assistant that summarizes dialogues concisely and accurately."},
        {"role": "user", 
        "content": f"Please summarize the following dialogue:\n\n{dialogue}"},
    ]
    if summary is not None:
        messages.append({"role": "assistant", "content": summary})
    
    formatted_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=(summary is None),
    )
    return formatted_text

def load_data(file_path: str) -> Dataset:
    """
    加载 CSV 文件为 HuggingFace Dataset
    
    Args:
        file_path: CSV 文件路径
        
    Returns:
        Dataset 对象
    """
    dataset = load_dataset(
        "csv",
        data_files=file_path,
        split="train"
    )
    return dataset

def find_assistant_start(input_ids: list, tokenizer: PreTrainedTokenizer) -> int:
    """
    找到 assistant 回复开始的位置
    
    Args:
        input_ids: token ID 列表
        tokenizer: tokenizer 对象
        
    Returns:
        assistant 开始位置的索引，如果找不到返回 -1
    """
    assistant_tokens = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    
    for i in range(len(input_ids) - len(assistant_tokens) + 1):
        if input_ids[i:i + len(assistant_tokens)] == assistant_tokens:
            return i + len(assistant_tokens)
    
    return -1


def preprocess_function(examples: dict, tokenizer: PreTrainedTokenizer = None, max_length: int = 512) -> dict:
    """
    对数据进行 tokenize 并处理标签
    
    只计算 assistant 回复部分的损失，用户输入部分设为 -100
    
    Args:
        examples: 批量样本
        tokenizer: tokenizer 对象
        max_length: 最大序列长度
        
    Returns:
        tokenized 字典，包含 input_ids, attention_mask, labels
    """
    formatted_texts = [
        format_prompt(dialogue, summary, tokenizer)
        for dialogue, summary in zip(examples['dialogue'], examples['summary'])
    ]

    tokenized = tokenizer(
        formatted_texts, 
        max_length=max_length, 
        truncation=True, 
        padding=False, 
        return_tensors=None
    )
    
    all_input_ids = []
    all_attention_mask = []
    all_labels = []
    
    for i in range(len(tokenized["input_ids"])):
        input_ids = list(tokenized["input_ids"][i])
        attention_mask = list(tokenized["attention_mask"][i])
        labels = input_ids.copy()
        
        assistant_start = find_assistant_start(input_ids, tokenizer)
        
        if assistant_start != -1:
            labels = [-100] * assistant_start + labels[assistant_start:]
        
        all_input_ids.append(input_ids)
        all_attention_mask.append(attention_mask)
        all_labels.append(labels)
    
    return {
        "input_ids": all_input_ids,
        "attention_mask": all_attention_mask,
        "labels": all_labels,
    }

def prepare_datasets(
    train_path: str,
    val_path: str,
    model_name: str,
    max_length: int = 512
) -> tuple[Dataset, Dataset, PreTrainedTokenizer]:
    """
    整合所有数据处理步骤
    
    Args:
        train_path: 训练集路径
        val_path: 验证集路径
        model_name: 模型名称
        max_length: 最大序列长度
        
    Returns:
        (训练数据集, 验证数据集, tokenizer)
    """
    tokenizer = get_tokenizer(model_name)
    
    train_dataset = load_data(train_path)
    val_dataset = load_data(val_path)
    
    train_dataset = train_dataset.map(
        lambda x: preprocess_function(x, tokenizer, max_length),
        batched=True,
        remove_columns=train_dataset.column_names,
        desc="Processing training data"
    )
    
    val_dataset = val_dataset.map(
        lambda x: preprocess_function(x, tokenizer, max_length),
        batched=True,
        remove_columns=val_dataset.column_names,
        desc="Processing validation data"
    )
    
    return train_dataset, val_dataset, tokenizer
