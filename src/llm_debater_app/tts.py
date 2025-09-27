import torch


def setup_tts_model(language, model_id):
    """
    Load Sillero TTS model
    """
    model, _ = torch.hub.load(
        repo_or_dir='snakers4/silero-models',
        model='silero_tts',
        language=language,
        speaker=model_id
    )
    return model

def tts(model, text, sample_rate, speaker):
    """
    Turn text into audio
    """
    audio = model.apply_tts(
        text=text,
        sample_rate=sample_rate,
        speaker=speaker
    )
    return audio



