"""
完整测试集评估脚本
- 在测试集上进行批量评估
- 实时进度监控
- 结果上传到 wandb
"""

import torch
import wandb
from tqdm import tqdm
from transformers import AutoModelForCausalLM
from peft import PeftModel
from datasets import load_dataset
from rouge_score import rouge_scorer
import time
from datetime import timedelta

from config_cloud import config
from data import get_tokenizer, format_prompt


def load_model_for_evaluation(model_path: str = None, device: str = "cuda"):
    """加载模型用于评估"""
    base_model_path = config.model.model_name_or_path
    
    print(f"加载 tokenizer: {base_model_path}")
    tokenizer = get_tokenizer(base_model_path)
    
    print(f"加载基础模型: {base_model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        trust_remote_code=config.model.trust_remote_code,
        torch_dtype=torch.float16,
        device_map=device
    )
    
    if model_path is not None:
        print(f"加载 LoRA 适配器: {model_path}")
        model = PeftModel.from_pretrained(model, model_path)
    
    model.eval()
    return model, tokenizer


def generate_summary(model, tokenizer, dialogue: str, max_new_tokens: int = 128, device: str = "cuda"):
    """生成摘要"""
    prompt = format_prompt(dialogue=dialogue, summary=None, tokenizer=tokenizer)
    
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=config.data.max_length)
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


def compute_rouge_scores(predictions, references):
    """计算 ROUGE 分数"""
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


def evaluate_on_testset(model, tokenizer, test_dataset, device: str = "cuda", batch_size: int = 1):
    """
    在测试集上进行完整评估
    
    Args:
        model: 模型
        tokenizer: tokenizer
        test_dataset: 测试数据集
        device: 设备
        batch_size: 批次大小（目前只支持1）
    
    Returns:
        predictions: 预测摘要列表
        references: 参考摘要列表
        rouge_scores: ROUGE 分数
    """
    predictions = []
    references = []
    
    total_samples = len(test_dataset)
    print(f"\n开始评估 {total_samples} 个样本...")
    print("=" * 60)
    
    # 初始化 wandb
    wandb.init(
        project=config.training.wandb_project,
        name=f"{config.training.wandb_run_name}-evaluation",
        config={
            "model_path": config.model.model_name_or_path,
            "test_samples": total_samples,
            "max_new_tokens": config.eval.rouge_max_new_tokens,
        }
    )
    
    start_time = time.time()
    
    # 使用 tqdm 创建进度条
    with tqdm(total=total_samples, desc="评估进度", unit="sample") as pbar:
        for i in range(total_samples):
            sample_start_time = time.time()
            
            # 获取数据
            dialogue = test_dataset[i]["dialogue"]
            reference = test_dataset[i]["summary"]
            
            # 生成摘要
            prediction = generate_summary(
                model=model,
                tokenizer=tokenizer,
                dialogue=dialogue,
                max_new_tokens=config.eval.rouge_max_new_tokens,
                device=device
            )
            
            predictions.append(prediction)
            references.append(reference)
            
            # 计算当前样本的耗时
            sample_time = time.time() - sample_start_time
            
            # 计算预估剩余时间
            elapsed_time = time.time() - start_time
            avg_time_per_sample = elapsed_time / (i + 1)
            remaining_samples = total_samples - (i + 1)
            estimated_remaining_time = avg_time_per_sample * remaining_samples
            
            # 更新进度条信息
            pbar.set_postfix({
                '耗时/样本': f'{sample_time:.2f}s',
                '预计剩余': str(timedelta(seconds=int(estimated_remaining_time)))
            })
            pbar.update(1)
            
            # 每10个样本记录一次到 wandb
            if (i + 1) % 10 == 0:
                # 计算当前已处理样本的 ROUGE 分数
                current_rouge = compute_rouge_scores(predictions, references)
                
                wandb.log({
                    "eval/progress": (i + 1) / total_samples * 100,
                    "eval/samples_processed": i + 1,
                    "eval/avg_time_per_sample": avg_time_per_sample,
                    "eval/current_rouge1": current_rouge['rouge1'],
                    "eval/current_rouge2": current_rouge['rouge2'],
                    "eval/current_rougeL": current_rouge['rougeL'],
                })
    
    # 计算最终 ROUGE 分数
    final_rouge_scores = compute_rouge_scores(predictions, references)
    
    total_time = time.time() - start_time
    
    print("\n" + "=" * 60)
    print("评估完成!")
    print("=" * 60)
    print(f"总样本数: {total_samples}")
    print(f"总耗时: {timedelta(seconds=int(total_time))}")
    print(f"平均耗时/样本: {total_time/total_samples:.2f}s")
    print(f"\n最终 ROUGE 分数:")
    print(f"  ROUGE-1: {final_rouge_scores['rouge1']:.4f}")
    print(f"  ROUGE-2: {final_rouge_scores['rouge2']:.4f}")
    print(f"  ROUGE-L: {final_rouge_scores['rougeL']:.4f}")
    
    # 记录最终结果到 wandb
    wandb.log({
        "eval/total_samples": total_samples,
        "eval/total_time_seconds": total_time,
        "eval/avg_time_per_sample": total_time/total_samples,
        "eval/final_rouge1": final_rouge_scores['rouge1'],
        "eval/final_rouge2": final_rouge_scores['rouge2'],
        "eval/final_rougeL": final_rouge_scores['rougeL'],
    })
    
    # 保存一些预测示例到 wandb
    sample_table = wandb.Table(columns=["Dialogue", "Reference", "Prediction"])
    for i in range(min(10, total_samples)):  # 保存前10个样本
        sample_table.add_data(
            test_dataset[i]["dialogue"][:200] + "...",  # 截断显示
            references[i],
            predictions[i]
        )
    
    wandb.log({"prediction_samples": sample_table})
    
    wandb.finish()
    
    return predictions, references, final_rouge_scores


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="在测试集上进行完整评估")
    parser.add_argument(
        "--model_path",
        type=str,
        default="./outputs",
        help="LoRA 适配器路径 (默认: ./outputs)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="运行设备 (默认: cuda)"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("完整测试集评估")
    print("=" * 60)
    print(f"模型路径: {args.model_path}")
    print(f"设备: {args.device}")
    print(f"测试数据: {config.data.test_file}")
    print("=" * 60)
    
    # 加载模型
    model, tokenizer = load_model_for_evaluation(args.model_path, args.device)
    
    # 加载测试数据
    print(f"\n加载测试数据...")
    test_dataset = load_dataset("csv", data_files=config.data.test_file, split="train")
    print(f"测试集大小: {len(test_dataset)}")
    
    # 进行评估
    predictions, references, rouge_scores = evaluate_on_testset(
        model=model,
        tokenizer=tokenizer,
        test_dataset=test_dataset,
        device=args.device
    )
    
    # 保存预测结果到文件
    import json
    output_file = "/tmp/llm1/code/test_predictions.json"
    results = {
        "rouge_scores": rouge_scores,
        "predictions": [
            {
                "dialogue": test_dataset[i]["dialogue"],
                "reference": references[i],
                "prediction": predictions[i]
            }
            for i in range(len(predictions))
        ]
    }
    
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n预测结果已保存到: {output_file}")
    print("\n评估完成!")


if __name__ == "__main__":
    main()
