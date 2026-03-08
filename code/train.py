import torch
from transformers import TrainingArguments, Trainer, DataCollatorForSeq2Seq
from config_cloud import config
from data import prepare_datasets, load_data
from model import get_model_and_tokenizer


def get_training_arguments():
    """
    获取训练参数配置
    
    Returns:
        TrainingArguments 对象
    """
    training_args = TrainingArguments(
        output_dir=config.training.output_dir,
        num_train_epochs=config.training.num_train_epochs,
        per_device_train_batch_size=config.training.per_device_train_batch_size,
        per_device_eval_batch_size=config.training.per_device_eval_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        warmup_ratio=config.training.warmup_ratio,
        logging_steps=config.training.logging_steps,
        save_steps=config.training.save_steps,
        eval_steps=config.training.eval_steps,
        save_total_limit=config.training.save_total_limit,
        fp16=config.training.fp16,
        bf16=config.training.bf16,
        gradient_checkpointing=config.training.gradient_checkpointing,
        optim=config.training.optim,
        report_to=config.training.report_to,
        run_name=config.training.wandb_run_name if config.training.report_to == "wandb" else None,
        eval_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )
    
    return training_args


def evaluate_model(model, tokenizer, val_dataset, device: str):
    """
    评估模型 ROUGE 指标
    
    Args:
        model: 模型
        tokenizer: tokenizer
        val_dataset: 验证数据集
        device: 设备
    """
    from evaluate import evaluate_on_dataset
    
    print("\n" + "=" * 50)
    print("评估模型 ROUGE 指标")
    print("=" * 50)
    
    rouge_scores = evaluate_on_dataset(
        model=model,
        tokenizer=tokenizer,
        dataset=val_dataset,
        max_new_tokens=config.eval.rouge_max_new_tokens,
        device=device
    )
    
    print(f"\nROUGE-1: {rouge_scores['rouge1']:.4f}")
    print(f"ROUGE-2: {rouge_scores['rouge2']:.4f}")
    print(f"ROUGE-L: {rouge_scores['rougeL']:.4f}")
    
    return rouge_scores


def train():
    """
    主训练函数
    """
    wandb_run = None
    
    if config.training.report_to == "wandb":
        import wandb
        wandb_run = wandb.init(
            project=config.training.wandb_project,
            name=config.training.wandb_run_name,
            config={
                "learning_rate": config.training.learning_rate,
                "epochs": config.training.num_train_epochs,
                "batch_size": config.training.per_device_train_batch_size,
                "gradient_accumulation_steps": config.training.gradient_accumulation_steps,
                "lora_r": config.lora.r,
                "lora_alpha": config.lora.lora_alpha,
                "lora_dropout": config.lora.lora_dropout,
                "max_length": config.data.max_length,
            }
        )
        print(f"Wandb 已初始化: {config.training.wandb_project}/{config.training.wandb_run_name}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    
    print("\n" + "=" * 50)
    print("步骤 1: 准备数据")
    print("=" * 50)
    train_dataset, val_dataset, tokenizer = prepare_datasets(
        train_path=config.data.train_file,
        val_path=config.data.val_file,
        model_name=config.model.model_name_or_path,
        max_length=config.data.max_length
    )
    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")
    
    print("\n" + "=" * 50)
    print("步骤 2: 准备模型")
    print("=" * 50)
    model, tokenizer = get_model_and_tokenizer(device=device)
    
    print("\n" + "=" * 50)
    print("步骤 3: 配置训练参数")
    print("=" * 50)
    training_args = get_training_arguments()
    
    print("\n" + "=" * 50)
    print("步骤 4: 创建训练器")
    print("=" * 50)
    
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )
    
    print("\n" + "=" * 50)
    print("步骤 5: 开始训练")
    print("=" * 50)
    trainer.train()
    
    print("\n" + "=" * 50)
    print("步骤 6: 保存模型")
    print("=" * 50)
    model.save_pretrained(config.training.output_dir)
    tokenizer.save_pretrained(config.training.output_dir)
    print(f"模型已保存到: {config.training.output_dir}")
    
    if config.eval.compute_rouge:
        val_raw_dataset = load_data(config.data.val_file)
        rouge_scores = evaluate_model(model, tokenizer, val_raw_dataset, device)
        
        if wandb_run is not None:
            import wandb
            wandb.log({
                "eval/rouge1": rouge_scores['rouge1'],
                "eval/rouge2": rouge_scores['rouge2'],
                "eval/rougeL": rouge_scores['rougeL'],
            })
    
    if wandb_run is not None:
        wandb_run.finish()
        print("Wandb 运行已结束")
    
    print("\n训练完成!")


if __name__ == "__main__":
    train()
