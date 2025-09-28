import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model_name = "Qwen/Qwen3-0.6B"  # 例如 "gpt2" 或 "meta-llama/Llama-2-7b-hf"
lora_output_dir = "./lora-output"

# 加载分词器
tokenizer = AutoTokenizer.from_pretrained(base_model_name)

# 加载基础模型
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    torch_dtype=torch.float32,
    device_map="auto"
)

# 应用 LoRA
model = PeftModel.from_pretrained(base_model, lora_output_dir)

# 进入 eval 模式
model.eval()

# 推理
prompt = "走回学校的路上被人拍了放在表白墙上"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        temperature=0.7,
        top_p=0.9,
    repetition_penalty=1.2  # 减少重复

    )

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
