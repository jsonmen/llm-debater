import whisper


def setup_stt_model(model_name: str, device):
    """
    Load STT Whisper model
    """
    model = whisper.load_model(model_name, device=device)
    return model


def stt(audio_data, model) -> str:
    """
    Return text which was in audio (STT)
    """
    data = whisper.pad_or_trim(audio_data)

    # make log-Mel spectrogram and move to the same device as the model
    mel = whisper.log_mel_spectrogram(data, n_mels=model.dims.n_mels).to(model.device)

    # decode the audio
    options = whisper.DecodingOptions()
    result = whisper.decode(model, mel, options)
    return result.text
