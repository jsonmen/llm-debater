import sounddevice as sd
import tkinter as tk
from tkinter import messagebox
from llm_debater_app.listen import setup_stt_model, stt
from llm_debater_app.llm import setup_llm_pipeline, setup_messages, llm_answer
from llm_debater_app.speak import setup_tts_model, tts
from llm_debater_app.config import (
    TTS_MODEL_ID,
    TTS_SAMPLE_RATE,
)  # TTS-related constants
from llm_debater_app.config import (
    LLM_MODEL_PATH,
    SYSTEM_PROMPT,
    GENERATION_ARGS,
    BASE_MODEL_NAME,
)  # LLM-related constants
from llm_debater_app.config import (
    RECORDING_MAX_DURATION,
    RECORDING_SAMPLE_RATE,
    STT_SAMPLE_RATE,
    STT_MODEL_NAME,
)  # STT-related constants
import numpy as np
import librosa
import torch
import time
import noisereduce as nr


class LLMDebaterApp:
    def __init__(self, root):
        # Window Settings
        self.root = root
        self.root.title("LLM Debater")
        self.root.geometry("300x200")
        self.root.resizable(False, False)

        # Recording variables
        self.recording = None
        self.is_recording = False
        self.duration = 0

        # Models
        self.device = self.select_device()
        self.stt_model = setup_stt_model(STT_MODEL_NAME, self.device)
        self.tts_model = setup_tts_model(TTS_MODEL_ID, self.device)
        self.llm_pipe = setup_llm_pipeline(LLM_MODEL_PATH, self.device, BASE_MODEL_NAME)

        # Messages
        self.messages = setup_messages(SYSTEM_PROMPT)

        # Create widgets
        self.create_widgets()

    def select_device(self):
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")

    def audio_processing(self, audio):
        # Initial Audio preprocessing
        processed_audio = audio[
            : int(self.duration * RECORDING_SAMPLE_RATE)
        ]  # Trim the recording to actual duration
        processed_audio = np.mean(processed_audio, axis=1).astype(
            np.float32
        )  # Average channels to mono
        processed_audio = librosa.resample(
            processed_audio, orig_sr=RECORDING_SAMPLE_RATE, target_sr=STT_SAMPLE_RATE
        )

        # Noise Cancelation Part
        processed_audio = nr.reduce_noise(y=processed_audio, sr=STT_SAMPLE_RATE)

        return processed_audio.astype(np.float32)  # Ensure audio data type is float32

    def create_widgets(self):
        # Button styling
        button_style = {
            "padx": 10,
            "pady": 5,
            "width": 15,
            "bg": "#E0E0E0",
            "fg": "#333333",
        }

        # Record button
        self.record_button = tk.Button(
            self.root, text="Record", command=self.toggle_record, **button_style
        )
        self.record_button.pack(pady=10)

        # Progress label
        self.progress_label = tk.Label(self.root, text="", bg="white", fg="#333333")
        self.progress_label.pack(pady=10)

    def toggle_record(self):
        if not self.is_recording:
            self.start_recording()
        else:
            self.stop_recording()

    def start_recording(self):
        try:
            self.recording = sd.rec(
                int(RECORDING_MAX_DURATION * RECORDING_SAMPLE_RATE),
                samplerate=RECORDING_SAMPLE_RATE,
                channels=2,
                blocking=False,
            )
            self.is_recording = True
            self.duration = 0
            self.record_button.config(text="Stop", bg="#FF6347", fg="white")
            self.update_recording_progress()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start recording: {e}")

    def stop_recording(self):
        try:
            sd.stop()
            self.is_recording = False
            self.record_button.config(text="Record", bg="#E0E0E0", fg="#333333")

            if self.recording is not None:
                processed_audio = self.audio_processing(self.recording)
                text = stt(processed_audio, self.stt_model)
                self.progress_label.config(text=text)

                answer, self.messages = llm_answer(
                    text, self.messages, self.llm_pipe, GENERATION_ARGS
                )
                tts_audio = tts(self.tts_model, answer)

                time.sleep(0.5)
                sd.play(tts_audio, TTS_SAMPLE_RATE)
                sd.wait()

        except Exception as e:
            messagebox.showerror("Error", f"Failed to stop recording: {e}")
            print(e)

    def update_recording_progress(self):
        if self.is_recording:
            self.duration += 1
            self.progress_label.config(text=f"Recording: {self.duration}s")
            if self.duration < RECORDING_MAX_DURATION:
                self.root.after(1000, self.update_recording_progress)
            else:
                self.stop_recording()


def main():
    root = tk.Tk()
    LLMDebaterApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
