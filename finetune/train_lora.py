"""Project 2 step 2: LoRA fine-tune a small open model. Run on a GPU (e.g. free Colab T4).
    pip install transformers peft datasets accelerate trl
    python finetune/prepare_data.py && python finetune/train_lora.py
NOTE: not executed in the authoring sandbox (no GPU / no HF access)."""
import os
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

BASE = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
ds = load_dataset("json", data_files={"train": "finetune/data/train.jsonl", "validation": "finetune/data/val.jsonl"})
trainer = SFTTrainer(
    model=BASE, train_dataset=ds["train"], eval_dataset=ds["validation"],
    peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"),
    args=SFTConfig(output_dir="finetune/out", num_train_epochs=3, per_device_train_batch_size=2,
                   gradient_accumulation_steps=4, learning_rate=2e-4, logging_steps=5, eval_strategy="epoch",
                   save_strategy="epoch", report_to="none"))
trainer.train(); trainer.save_model("finetune/out/lora-adapter"); print("saved finetune/out/lora-adapter")
