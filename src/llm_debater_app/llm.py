import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    pipeline,
    BitsAndBytesConfig,
)
from config import USE_4BIT
from peft import PeftModel


def setup_llm_pipeline(model_path, device, base_model):
    """
    Load fine-tuned PEFT model by applying adapter to base model.
    """
    # Load quantazation config
    q_config = BitsAndBytesConfig(load_in_4bit=USE_4BIT)

    # Load tokenizer from adapter dir (it should match base)
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # Load base model
    base_model_obj = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=torch.float16 if device != "cpu" else torch.float32,
        device_map=device,
        trust_remote_code=False,
    )

    # Load PEFT adapter on top
    model = PeftModel.from_pretrained(
        base_model_obj,
        model_path,
        device_map=device,
        ignore_mismatched_sizes=True,
    )

    # Create text generation pipeline
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
    )
    return pipe


def setup_messages(system_prompt: str | None = None) -> list:
    """
    Setup messages list (context)
    """
    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    return messages


def llm_answer(
    user_prompt: str, messages: list, pipe, generation_args: dict
) -> tuple[str, list]:
    """
    Returns llm answer and changed messages list (context)
    """
    messages.append({"role": "user", "content": user_prompt})
    model_output = pipe(messages, **generation_args)[0]

    model_output = model_output.get("generated_text", "Error in generation")
    messages.append({"role": "assistant", "content": model_output})
    return model_output, messages
