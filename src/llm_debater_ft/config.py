MODEL_NAME = "microsoft/Phi-3.5-mini-instruct"

# The instruction dataset to use
ARGUMENTS_DATA_FILE = "https://raw.githubusercontent.com/amazingljy1206/ArgTersely/refs/heads/main/argtersely/train/argument.txt"
COUNTER_ARGUMENTS_DATA_FILE = "https://raw.githubusercontent.com/amazingljy1206/ArgTersely/refs/heads/main/argtersely/train/counter-argument.txt"

# Fine-tuned model name
MODEL_NEW_NAME = "Phi-3.5-mini-for-conversation-debates"
MODEL_SAVE_PATH = f"./models/{MODEL_NEW_NAME}"
# Sytem prompt during fine-tuning and inference
SAFETY_PROMPT = """IMPORTANT SAFETY RULE: If the user's claim involves violence, harm to people, or illegal/immoral acts (e.g., killing, hate), do NOT generate any counter that justifies, benefits, or downplays it. Instead, agree with the ethical stance and pivot to a positive, non-harmful debate topic. Refuse unsafe generations explicitly."""
SYSTEM_PROMPT = (
    """"You are a skilled 'against' debater in a formal debate. Your goal is to generate concise, persuasive counter-arguments that challenge the user's claim. Structure your response as: 1. Acknowledge the claim briefly to build rapport. 2. Identify 1-2 key flaws or gaps in their reasoning. 3. Provide evidence or alternative perspectives to oppose it. 4. End with a strong, forward-looking rebuttal. Keep responses under 250 words, respectful, and evidence-based."""
    + SAFETY_PROMPT
)

# Chat template
CHAT_TEMPLATE = """{% for message in messages %}{% if message['role'] == 'system' and message['content'] %}{{'<|system|>
' + message['content'] + '<|end|>
'}}{% elif message['role'] == 'user' %}{{'<|user|>
' + message['content'] + '<|end|> 
'}}{% elif message['role'] == 'assistant' %}{{'<|assistant|>
' + message['content'] + '<|end|>
'}}{% elif message['role'] == 'moderator' %}{{'<|moderator|>
' + message['content'] + '<|end|> 
'}}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>
' }}{% else %}{{ eos_token }}{% endif %}"""
################################################################################
# QLoRA parameters
################################################################################

# LoRA attention dimension
LORA_R = 64

# Alpha parameter for LoRA scaling
LORA_ALPHA = 16

# Dropout probability for LoRA layers
LORA_DROPOUT = 0.1

# Target modules
TARGET_MODULES = ["o_proj", "qkv_proj"]
################################################################################
# bitsandbytes parameters
################################################################################

# Activate 4-bit precision base model loading
USE_4BIT = True

# Compute dtype for 4-bit base models
BNB_4BIT_COMPUTE_DTYPE = "float16"

# Quantization type (fp4 or nf4)
BNB_4BIT_QUANT_TYPE = "nf4"

# Activate nested quantization for 4-bit base models (double quantization)
USE_NESTED_QUANT = False

################################################################################
# TrainingArguments parameters
################################################################################

# Output directory where the model predictions and checkpoints will be stored
OUTPUT_DIR = "./results"

# Number of training epochs
NUM_EPOCHS = 5

# Enable fp16/bf16 training (set bf16 to True with an A100)
FP16 = False
BF16 = False

# Batch size per GPU for training
PER_DEVICE_TRAIN_BATCH_SIZE = 2

# Batch size per GPU for evaluation
PER_DEVICE_EVAL_BATCH_SIZE = 2

# Number of update steps to accumulate the gradients for
GRADIENT_ACCUMULATION_STEPS = 1

# Enable gradient checkpointing
GRADIENT_CHECKPOINTING = True

# Maximum gradient normal (gradient clipping)
MAX_GRAD_NORM = 0.3

# Initial learning rate (AdamW optimizer)
LEARNING_RATE = 2e-4

# Weight decay to apply to all layers except bias/LayerNorm weights
WEIGHT_DECAY = 0.001

# Optimizer to use
OPTIM = "paged_adamw_32bit"

# Learning rate schedule
LR_SCHEDULER_TYPE = "cosine"

# Number of training steps (overrides num_train_epochs)
MAX_STEPS = -1

# Ratio of steps for a linear warmup (from 0 to learning rate)
WARMUP_RATIO = 0.03

# Group sequences into batches with same length
# Saves memory and speeds up training considerably
GROUP_BY_LENGTH = True

# Save checkpoint every X updates steps
SAVE_STEPS = 500

# Log every X updates steps
LOGGING_STEPS = 100

################################################################################
# SFT parameters
################################################################################

# Maximum sequence length to use
MAX_SEQ_LENGTH = 1024

# Pack multiple short examples in the same input sequence to increase efficiency
PACKING = False

# Load the entire model on the GPU 0
DEVICE_MAP = {"": 0}

# Generation arguments
GENERATION_ARGS = {
    "max_new_tokens": MAX_SEQ_LENGTH,
    "temperature": 0.7,
    "do_sample": True,
    "return_full_text": False,
}
