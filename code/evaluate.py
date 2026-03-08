import torch
import numpy as np
from typing import List, Dict, Any
from transformers import PreTrainedTokenizer, PreTrainedModel
from rouge_score import rouge_scorer
from config_cloud import config
from data import format_prompt


def compute_rouge_scores(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """
    计算 ROUGE 指标
    
    Args:
        predictions: 预测摘要列表
        references: 参考摘要列表
        
    Returns:
        包含 ROUGE-1, ROUGE-2, ROUGE-L 的字典
    """
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    scores = {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}
    
    for pred, ref in zip(predictions, references):
        result = scorer.score(ref, pred)
        scores['rouge1'] += result['rouge1'].fmeasure
        scores['rouge2'] += result['rouge2'].fmeasure
        scores['rougeL'] += result['rougeL'].fmeasure
    
    n = len(predictions)
    for key in scores:
        scores[key] = scores[key] / n if n > 0 else 0.0
    
    return scores


def generate_predictions(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dialogues: List[str],
    max_new_tokens: int = 128,
    device: str = "cpu"
) -> List[str]:
    """
    批量生成摘要
    
    Args:
        model: 模型
        tokenizer: tokenizer
        dialogues: 对话列表
        max_new_tokens: 最大生成 token 数
        device: 设备
        
    Returns:
        生成的摘要列表
    """
    predictions = []
    
    model.eval()
    with torch.no_grad():
        for dialogue in dialogues:
            prompt = format_prompt(dialogue=dialogue, summary=None, tokenizer=tokenizer)
            
            inputs = tokenizer(prompt, return_tensors="pt", padding=True)
            input_length = inputs["input_ids"].shape[1]
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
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
            
            predictions.append(summary.strip())
    
    return predictions


def compute_metrics(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dialogues: List[str],
    references: List[str],
    max_new_tokens: int = 128,
    device: str = "cpu"
) -> Dict[str, float]:
    """
    计算评估指标
    
    Args:
        model: 模型
        tokenizer: tokenizer
        dialogues: 对话列表
        references: 参考摘要列表
        max_new_tokens: 最大生成 token 数
        device: 设备
        
    Returns:
        包含 ROUGE 指标的字典
    """
    predictions = generate_predictions(
        model=model,
        tokenizer=tokenizer,
        dialogues=dialogues,
        max_new_tokens=max_new_tokens,
        device=device
    )
    
    rouge_scores = compute_rouge_scores(predictions, references)
    
    return rouge_scores


def evaluate_on_dataset(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dataset,
    max_samples: int = None,
    max_new_tokens: int = 128,
    device: str = "cpu"
) -> Dict[str, float]:
    """
    在数据集上评估模型
    
    Args:
        model: 模型
        tokenizer: tokenizer
        dataset: 数据集（需要包含 dialogue 和 summary 字段）
        max_samples: 最大评估样本数，None 表示评估全部
        max_new_tokens: 最大生成 token 数
        device: 设备
        
    Returns:
        包含 ROUGE 指标的字典
    """
    if max_samples is not None:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    dialogues = dataset['dialogue']
    references = dataset['summary']
    
    return compute_metrics(
        model=model,
        tokenizer=tokenizer,
        dialogues=dialogues,
        references=references,
        max_new_tokens=max_new_tokens,
        device=device
    )
