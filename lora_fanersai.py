# train_lora_mps.py
import os
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer
)
from peft import LoraConfig, get_peft_model

# -------- 配置 --------
model_dir = "./model"  # snapshot_download 的输出目录
data_dir = "./fanersai_sentences"  # 包含 train.csv / test.csv
output_dir = "./lora2"
num_train_epochs = 3
per_device_train_batch_size = 1  # M3 建议先从 1 开始
learning_rate = 2e-4
max_length = 512
# ---------------------

# 设备：M3 芯片 => MPS
device = torch.device("mps")

# 加载数据
dataset = load_dataset(
    "csv",
    data_files={
        "train": os.path.join(data_dir, "train.csv"),
        "validation": os.path.join(data_dir, "test.csv")
    }
)

# 假设 csv 只有一列文本，没有列名时 datasets 默认叫 "text"
text_field = dataset["train"].column_names[0]

# 加载 tokenizer 和模型
tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token or "[PAD]"

model = AutoModelForCausalLM.from_pretrained(model_dir)
model.to(device)

# 分词
def tokenize_fn(examples):
    texts = examples[text_field]
    if isinstance(texts, str):
        texts = [texts]
    return tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        return_attention_mask=True
    )

tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=dataset["train"].column_names)

# 数据整理器
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# LoRA 配置
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)

# 训练参数
training_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=per_device_train_batch_size,
    per_device_eval_batch_size=per_device_train_batch_size,
    num_train_epochs=num_train_epochs,
    learning_rate=learning_rate,
    logging_steps=10,
    save_strategy="epoch",
    eval_strategy="epoch",
    remove_unused_columns=False,
    bf16=True,         # M3 推荐 bfloat16
    fp16=False,
    push_to_hub=False
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    data_collator=data_collator
)

# 开始训练
trainer.train()

# 保存 LoRA 权重和 tokenizer
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

print("训练完成，LoRA 输出目录:", output_dir)
