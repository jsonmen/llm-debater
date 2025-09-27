from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from config import MODEL_SAVE_PATH, SYSTEM_PROMPT, GENERATION_ARGS
import torch


def inference(user_prompt, system_promt, model_path):
    """
    Model inference for one user prompt
    """
    messages = []
    model = AutoModelForCausalLM.from_pretrained(model_path) 

    tokenizer = AutoTokenizer.from_pretrained(model_path) 
    if system_promt is not None:
        messages.append({"role": "system", "content": system_promt}) 
    if user_prompt is not None:
        messages.append({"role": "user", "content": user_prompt})

    pipe = pipeline( 
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        device_map="cuda" if torch.cuda.is_available() else None,
        return_full_text=False,
    ) 

    output = pipe(messages, **GENERATION_KWARGS) 
    return output[0]['generated_text']

def chat(system_promt, model_path):
    """
    Chat with model
    """
    messages = []
    model = AutoModelForCausalLM.from_pretrained(model_path) 

    tokenizer = AutoTokenizer.from_pretrained(model_path)   

    pipe = pipeline( 
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        device_map="cuda" if torch.cuda.is_available() else None,
        return_full_text=False,
    ) 
    if system_promt is not None:
        messages.append({"role": "system", "content": system_promt})

    user_prompt = None
    while user_prompt != "quit":
        user_prompt = input("Interact with model: ")

        if user_prompt:
            messages.append({"role": "user", "content": user_prompt}) 
            model_output = pipe(messages, **GENERATION_ARGS)[0]
            model_output_text = model_output.get("generated_text", "Error in generation")
            messages.append({"role": "assistant", "content": model_output_text})
            print(model_output_text)
    

def main():
    chat(SYSTEM_PROMPT, MODEL_SAVE_PATH)

if __name__ == "__main__":
    main()