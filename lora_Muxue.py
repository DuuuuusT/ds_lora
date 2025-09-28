import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer
)
from peft import LoraConfig, get_peft_model, PeftModel

# ==============================
# 1. 基础配置
# ==============================
base_model_name = "./model"  # 你的基础模型目录
lora_output_dir = "./lora2"  # LoRA 输出目录
dataset_path = "./database/Muice-Dataset/train.jsonl"  # 训练集路径
testset_path = "./database/Muice-Dataset/test.jsonl"   # 验证集路径

# ==============================
# 2. 加载模型和分词器
# ==============================
tokenizer = AutoTokenizer.from_pretrained(base_model_name)

base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    dtype=torch.float32,  # Mac M 系列建议 float32 或 bf16
    device_map="auto"
)

# ==============================
# 3. 数据预处理
# ==============================
def preprocess(example):
    """把 system+human 拼成 prompt，把 assistant 作为 target"""
    system_prompt = f"系统: {example['system']}\n"
    conversation = example["conversation"][0]
    human = f"用户: {conversation['human']}\n助手:"
    assistant = conversation["assistant"]

    input_text = system_prompt + human
    target_text = assistant
    return {"input_text": input_text, "target_text": target_text}

dataset = load_dataset("json", data_files={"train": dataset_path, "test": testset_path})
dataset = dataset.map(preprocess)

# ==============================
# 4. tokenize
# ==============================
def tokenize(example):
    """使用 tokenizer 直接处理输入和输出，并生成 labels"""
    model_inputs = tokenizer(
        example["input_text"],
        truncation=True,
        max_length=512,
        padding="max_length"
    )
    labels = tokenizer(
        example["target_text"],
        truncation=True,
        max_length=512,
        padding="max_length"
    )["input_ids"]

    model_inputs["labels"] = labels
    return model_inputs

tokenized_dataset = dataset.map(
    tokenize,
    remove_columns=["system", "conversation", "input_text", "target_text"]
)

# ==============================
# 5. 配置 LoRA
# ==============================
peft_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],  # 注意力层常用
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(base_model, peft_config)

# ==============================
# 6. 训练参数
# ==============================
training_args = TrainingArguments(
    output_dir=lora_output_dir,
    per_device_train_batch_size=2,
    logging_steps=10,
    save_steps=100,
    num_train_epochs=3,
    learning_rate=2e-4,
    fp16=False,  # Mac M 系列不要开 fp16
    save_total_limit=2,
    push_to_hub=False,
    do_eval=True,
    eval_steps=50,
    remove_unused_columns=False  # ✅ 保留 input_ids 和 labels
)

# ==============================
# 7. Trainer
# ==============================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["test"],
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)

# ==============================
# 8. 开始训练
# ==============================
trainer.train()

# 保存 LoRA 权重
model.save_pretrained(lora_output_dir)
tokenizer.save_pretrained(lora_output_dir)

print(f"✅ 训练完成，LoRA 已保存到 {lora_output_dir}")
