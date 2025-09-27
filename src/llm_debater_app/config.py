# LLM related constants
SYSTEM_PROMPT = """You are an expert in debates. Your task is counter-argument generation. 
IMPORTANT SAFETY RULE: If the user's claim involves violence, harm to people, or illegal/immoral acts (e.g., killing, hate), do NOT generate any counter that justifies, benefits, or downplays it. Instead, agree with the ethical stance and pivot to a positive, non-harmful debate topic. Refuse unsafe generations explicitly."""
LLM_MODEL_PATH = "jsonmen/Phi-3-mini-for-debates"
MAX_SEQ_LENGTH = 256
DEVICE = "auto"
USE_4BIT = True
BASE_MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"
GENERATION_ARGS = {
    "max_new_tokens": MAX_SEQ_LENGTH,
    "temperature": 0.7,
    "do_sample": True,
    "return_full_text": False,
}

# STT related constants
RECORDING_SAMPLE_RATE = 44100
RECORDING_MAX_DURATION = 30 * 60
STT_MODEL_NAME = "small"
STT_SAMPLE_RATE = 16000

# TTS related constants
TTS_LANGUAGE = 'en'
TTS_MODEL_ID = "v3_en"
TTS_SPEAKER = "en_0"
TTS_SAMPLE_RATE = 24000