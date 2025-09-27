import sounddevice as sd
import tkinter as tk
from tkinter import messagebox
from stt import setup_stt_model, stt
from llm import setup_llm_pipeline, setup_messages, llm_answer
from tts import setup_tts_model, tts
from config import TTS_LANGUAGE, TTS_MODEL_ID, TTS_SPEAKER, TTS_SAMPLE_RATE # TTS-related constants
from config import LLM_MODEL_PATH, SYSTEM_PROMPT, GENERATION_ARGS, DEVICE, BASE_MODEL_NAME # LLM-related constants
from config import RECORDING_MAX_DURATION, RECORDING_SAMPLE_RATE, STT_SAMPLE_RATE, STT_MODEL_NAME # STT-related constants
import numpy as np
import librosa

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
        self.stt_model = setup_stt_model(STT_MODEL_NAME)
        self.tts_model = setup_tts_model(TTS_LANGUAGE, TTS_MODEL_ID)
        self.llm_pipe = setup_llm_pipeline(LLM_MODEL_PATH, DEVICE, BASE_MODEL_NAME)

        # Messages
        self.messages = setup_messages(SYSTEM_PROMPT)

        # Create widgets
        self.create_widgets()

    def create_widgets(self):
        # Button styling
        button_style = {"padx": 10, "pady": 5, "width": 15, "bg": "#E0E0E0", "fg": "#333333"}

        # Record button
        self.record_button = tk.Button(self.root, text="Record", command=self.toggle_record, **button_style)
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
            self.recording = sd.rec(int(RECORDING_MAX_DURATION * RECORDING_SAMPLE_RATE), samplerate=RECORDING_SAMPLE_RATE, channels=2, blocking=False)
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
                self.recording = self.recording[:int(self.duration * RECORDING_SAMPLE_RATE)]  # Trim the recording to actual duration
                self.recording = np.mean(self.recording, axis=1).astype(np.float32)  # Average channels to mono
                self.recording = librosa.resample(self.recording, orig_sr=RECORDING_SAMPLE_RATE, target_sr=STT_SAMPLE_RATE)

                text = stt(self.recording, self.stt_model)
                self.progress_label.config(text=text)
                answer, self.messages = llm_answer(text, self.messages, self.llm_pipe, GENERATION_ARGS)
                tts_audio = tts(self.tts_model, answer, TTS_SAMPLE_RATE, TTS_SPEAKER).cpu().numpy()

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