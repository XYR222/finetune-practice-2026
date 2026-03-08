import torch
from transformers import TrainingArguments, Trainer, DataCollatorForSeq2Seq
from config import config
from data import prepare_datasets
from model import get_model_and_tokenizer


def test_training_initialization():
    """测试训练初始化"""
    print("=" * 50)
    print("测试训练初始化")
    print("=" * 50)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    
    print("\n步骤 1: 准备数据")
    train_dataset, val_dataset, tokenizer = prepare_datasets(
        train_path=config.data.train_file,
        val_path=config.data.val_file,
        model_name=config.model.model_name_or_path,
        max_length=config.data.max_length
    )
    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")
    
    print("\n步骤 2: 准备模型")
    model, tokenizer = get_model_and_tokenizer(device=device)
    
    print("\n步骤 3: 配置训练参数")
    training_args = TrainingArguments(
        output_dir=config.training.output_dir,
        num_train_epochs=1,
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
        report_to="none",
        eval_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )
    print("✓ 训练参数配置成功")
    
    print("\n步骤 4: 创建 Data Collator")
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100
    )
    print("✓ Data Collator 创建成功")
    
    print("\n步骤 5: 创建 Trainer")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )
    print("✓ Trainer 创建成功")
    
    print("\n步骤 6: 测试单个训练步骤")
    train_dataloader = trainer.get_train_dataloader()
    batch = next(iter(train_dataloader))
    print(f"Batch keys: {batch.keys()}")
    print(f"input_ids shape: {batch['input_ids'].shape}")
    print(f"attention_mask shape: {batch['attention_mask'].shape}")
    print(f"labels shape: {batch['labels'].shape}")
    
    print("\n" + "=" * 50)
    print("所有测试通过!")
    print("=" * 50)


if __name__ == "__main__":
    test_training_initialization()
