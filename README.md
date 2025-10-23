# Voice AI Podcast Player

A hackathon project built in 1h30min using Pipecat on 23/10/2025. No prize, understandable. 

Better entries included:
1. OpenAI Realtime API that live completed a form.
2. Layercode that did disaster response guidance, integrating with OpenMaps to enable searching for local police stations.

This is an interactive podcast player that lets you control playback and ask questions about the content using voice commands.

## What it does

- Plays a podcast through your browser
- Voice-controlled playback (play segments, stop)
- Q&A capability - ask questions about the podcast content and get AI-generated answers
- Uses speech-to-text, LLM inference, and text-to-speech for natural conversation

## Setup

### Prerequisites

#### Environment

- Python 3.10 or later
- [uv](https://docs.astral.sh/uv/getting-started/installation/) package manager installed

#### API Keys Required

- [Deepgram](https://console.deepgram.com/signup) - Speech-to-Text
- [OpenAI](https://auth.openai.com/create-account) - LLM inference
- [ElevenLabs](https://elevenlabs.io/) - Text-to-Speech

### Installation

1. Clone this repository

   ```bash
   git clone https://github.com/yourusername/hackathon-voice-ai.git
   cd hackathon-voice-ai
   ```

2. Configure your API keys

   Create a `.env` file:

   ```bash
   cp env.example .env
   ```

   Then add your API keys:

   ```ini
   DEEPGRAM_API_KEY=your_deepgram_api_key
   OPENAI_API_KEY=your_openai_api_key
   ELEVENLABS_API_KEY=your_elevenlabs_api_key
   ```

3. Install dependencies

   ```bash
   uv sync
   ```

### Run the app

```bash
uv run main.py
```

Open http://localhost:7860 in your browser and click `Connect` to start interacting with the podcast.

## How to use

- Say "Play the podcast" to start playback
- Say "Play from 30 to 60 seconds" to play a specific segment
- Say "Stop" to stop playback
- Ask questions about the podcast content (make sure you have a transcript.md file)

## Tech Stack

- **Pipecat** - Voice AI framework
- **Deepgram** - Speech-to-Text
- **OpenAI** - LLM for Q&A
- **ElevenLabs** - Text-to-Speech
- **WebRTC** - Real-time audio streaming
