import torch
import numpy as np
from TTS.api import TTS
from TTS.tts.configs.xtts_config import XttsConfig, XttsAudioConfig
from TTS.config.shared_configs import BaseDatasetConfig
from TTS.tts.models.xtts import XttsArgs

torch.serialization.add_safe_globals(
    [XttsConfig, XttsAudioConfig, BaseDatasetConfig, XttsArgs]
)


def setup_tts_model(model_id, device):
    """
    Load TTS model
    """
    return TTS(model_id).to(device)


def tts(model: TTS, text: str):
    """
    Turn text into audio
    """
    audio = model.tts(text)
    return np.array(audio)


if __name__ == "__main__":
    from llm_debater_app.config import TTS_MODEL_ID

    tts_model = setup_tts_model(TTS_MODEL_ID, "cuda")
    print(tts_model.speakers)
