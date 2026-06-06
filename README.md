
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
This project is in archive right now i will return to it when i have some time
## Overview

**Voice-Controlled LLM Debater** is an experimental beta application that leverages large language models (LLMs) for real-time debate simulations. Speak your argument, and the app uses an LLM to generate intelligent counter-arguments, responding via text-to-speech (TTS) for a natural, voice-driven conversation. Built with Python, it integrates speech recognition, LLM inference, and TTS to create an interactive debating partner-perfect for practicing rhetoric, exploring ideas, or just having fun with AI.

This project is in **beta preview**, focusing on core voice interaction and debate logic. It's trained on paired argument-counter-argument datasets to improve response quality, but we're iterating rapidly.

### Key Features
- **Voice Input**: Real-time speech-to-text using libraries like `openai-whisper` for hands-free operation.
- **LLM-Powered Debates**: Generates context-aware counter-arguments using fine-tuned models
- **Voice Output**: TTS synthesis for responsive, spoken replies.
- **Modular Design**: Easy to extend with new models, voices, or debate topics.
- **Local-First**: Runs offline where possible, with optional cloud LLM integration.

## Quick Start

### Prerequisites
- Python 3.11+
- Poetry for dependency management
- Microphone and speakers (for voice features)
- Optional: GPU for faster LLM inference (e.g., via CUDA)

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/jsonmen/llm-debater.git
   cd llm-debater
   ```

2. Set up the virtual environment and install dependencies:
   ```bash
   poetry shell
   poetry install
   ```

### Running the App
Launch the debate interface:
```bash
python src/llm_debater_app/app.py
```

- The app will initialize speech recognition and TTS.
- Speak your opening argument when prompted.
- Listen to the AI's counter-argument and respond to continue the debate.

Example interaction:
```
User (spoken): "Pineapple belongs on pizza because it adds a sweet contrast."
AI (spoken): "While sweetness can enhance flavors, pineapple's acidity overwhelms traditional toppings, diluting the savory essence of pizza."
```

## Usage Examples

### Basic Debate Mode
Start with a topic: "Debate the ethics of AI in hiring."
- The app captures your voice input.
- LLM generates a counter-point based on your statement and conversation history.
- TTS plays the response.

### Customizing the Debate
- **System Prompt**: Modify `SYSTEM_PROMPT` in `config.py` to bias the AI (e.g., "You are a witty philosopher debating in the style of Socrates.").


## Known Issues & Limitations

As this is a beta preview, expect rough edges. We're prioritizing fixes in this order:

1. **Counter-Argument Quality**: Generation can be repetitive or off-topic; improving with better fine-tuning data and prompts.
2. **Context Utilization**: Short memory window leads to forgetting prior points-expanding to 2048+ tokens soon.
3. **TTS Voice Quality**: Default voices sound robotic; experimenting with ElevenLabs or Coqui TTS integrations.
4. **Speech Recognition Accuracy**: Noisy environments cause mishears-add noise cancellation in v0.2.
5. **App Interface**: App builded with tkinter (very poor quality)
6. **Performance**: CPU-only inference is slow; GPU recommended for <5s responses.

Report bugs via GitHub Issues!

## Roadmap

- **v1.2**: Better UI


## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
