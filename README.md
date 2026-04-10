# Sonia - AI Sales Training Agent

Real-time voice AI agent that simulates a customer for sales training. Trainees practice selling through live conversation, while Sonia analyzes their performance using facial expression, voice prosody, and conversation data — then generates a detailed scorecard.

## How It Works

1. Trainee joins a voice channel and talks to Sonia (an AI customer played by OpenAI Realtime API via Agora RTC)
2. During the session, Hume AI analyzes the trainee's facial expressions and vocal tone in real time
3. After the session, Sonia generates a perception analysis report and a sales performance scorecard

## Tech Stack

- **Agora RTC SDK** — low-latency real-time voice
- **Agora Conversational AI Engine** — voice agent infrastructure
- **OpenAI Realtime API** (GPT-4o) — conversational AI with live audio
- **Hume AI** — facial expression measurement + voice prosody analysis
- **FastAPI** — backend server with WebSocket support

## Quick Start

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```
AGORA_APP_ID=your_app_id
AGORA_APP_CERT=your_app_cert
OPENAI_API_KEY=your_openai_key
HUME_API_KEY=your_hume_key
```

Run:

```bash
python main.py
```

Open `http://localhost:8080` in your browser.

## Demo

[Video demo](https://www.loom.com/share/e987b35a2ba245fab4a43f521b7dbb5f)

## Project Structure

```
main.py             — FastAPI server, endpoints, session reporting
agent.py            — Agora + OpenAI Realtime bridge, audio streaming
hume_analysis.py    — Facial expression & voice prosody analyzers
token_builder.py    — Agora RTC token generation
dashboard/          — Web UI for the training session
```
