from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    EvalPrediction,
)
from peft import LoraConfig, TaskType
from trl.trainer.sft_trainer import SFTTrainer, DataCollatorForLanguageModeling
from dataset import load_data
import numpy as np
import evaluate
from config import *
from datasets import load_dataset

"""
1. Add moderator token to the tokenizer
2. Try to give full debate conversation to model input 
"""


def setup_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|moderator|>"]})
    tokenizer.chat_template = CHAT_TEMPLATE
    return tokenizer


def setup_trainer():
    train_dataset = load_data(split="train")
    eval_dataset = load_data(split="test")

    tokenizer = setup_tokenizer()
    rouge = evaluate.load("rouge")

    def compute_metrics(eval_pred: EvalPrediction):
        predictions, labels = eval_pred.predictions, eval_pred.label_ids

        # Step 1: Handle predictions (logits -> token IDs)
        if isinstance(predictions, tuple):  # Sometimes multi-head
            predictions = predictions[0]
        predictions = np.argmax(predictions, axis=-1)  # Get most likely tokens

        # Step 2: Replace -100 in labels with pad_token_id (avoids overflow)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

        # Step 3: Decode to text
        pred_texts = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        label_texts = tokenizer.batch_decode(labels, skip_special_tokens=True)

        # Step 4: Compute metrics (e.g., ROUGE-L for counter overlap)
        result = rouge.compute(
            predictions=pred_texts, references=label_texts, use_stemmer=True
        )

        return {
            "rougeL": result["rougeL"].mean(),  # Or result["rougeL"].fmeasure for F1
            # Add more: e.g., "exact_match": np.mean([p.strip() == l.strip() for p, l in zip(pred_texts, label_texts)])
        }

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=USE_4BIT,
        bnb_4bit_quant_type=BNB_4BIT_QUANT_TYPE,
        bnb_4bit_compute_dtype=BNB_4BIT_COMPUTE_DTYPE,
        bnb_4bit_use_double_quant=USE_NESTED_QUANT,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, quantization_config=bnb_config, device_map=DEVICE_MAP
    )
    model.resize_token_embeddings(len(tokenizer))
    training_arguments = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        optim=OPTIM,
        save_steps=SAVE_STEPS,
        logging_steps=LOGGING_STEPS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        fp16=FP16,
        bf16=BF16,
        max_grad_norm=MAX_GRAD_NORM,
        max_steps=MAX_STEPS,
        warmup_ratio=WARMUP_RATIO,
        group_by_length=GROUP_BY_LENGTH,
        lr_scheduler_type=LR_SCHEDULER_TYPE,
        report_to="tensorboard",
        eval_strategy="steps",
        eval_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        eval_on_start=True,
    )

    peft_config = LoraConfig(
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        r=LORA_R,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=TARGET_MODULES,
    )
    data_collator = DataCollatorForLanguageModeling(
        pad_token_id=tokenizer.pad_token_id, pad_to_multiple_of=8
    )
    trainer = SFTTrainer(
        model=model,
        args=training_arguments,
        peft_config=peft_config,
        processing_class=tokenizer,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )
    return trainer


def train(trainer: SFTTrainer, model_save_path: str, push_to_hub: bool = True):
    trainer.train()
    trainer.save_model(model_save_path)
    if push_to_hub:
        trainer.push_to_hub()


if __name__ == "__main__":
    trainer = setup_trainer()
    train(trainer, MODEL_SAVE_PATH, push_to_hub=False)
