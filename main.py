"""Agora + OpenAI Realtime Voice Agent — HTTP Server.

Provides endpoints to start/stop the AI agent in Agora channels,
generate RTC tokens for browser clients, serve the web UI, and
stream video/emotion data via WebSocket.

Usage:
    python main.py
"""

import asyncio
import base64
import json
import logging
import os
import signal
import time

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import aiohttp
import uvicorn

from agent import RealtimeKitAgent
from token_builder import build_agora_token

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")

app = FastAPI(title="Agora Voice Agent")

# Config from environment
APP_ID = os.environ["AGORA_APP_ID"]
APP_CERT = os.environ.get("AGORA_APP_CERT", "")
OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-realtime-preview")
HUME_API_KEY = os.environ.get("HUME_API_KEY", "")
HUME_CONFIG_ID = os.environ.get("HUME_CONFIG_ID", "")
HEYGEN_API_KEY = os.environ.get("HEYGEN_API_KEY", "")
SERVER_PORT = int(os.environ.get("SERVER_PORT", "8080"))


# --- Shared state for UI communication ---

class AgentState:
    """Manages WebSocket clients and shared queues for video/emotion data."""

    def __init__(self):
        self.ws_clients: list[WebSocket] = []
        self.video_frame_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=5)
        self.latest_prosody: dict | None = None
        self.latest_face: dict | None = None
        # Session data for perception analysis
        self.session_face_history: list[dict] = []
        self.session_prosody_history: list[dict] = []
        self.session_transcripts: list[dict] = []
        self.session_start_time: float | None = None

    def start_session(self):
        self.session_face_history = []
        self.session_prosody_history = []
        self.session_transcripts = []
        self.session_start_time = time.time()

    def add_transcript(self, role: str, text: str):
        self.session_transcripts.append({
            "role": role,
            "text": text,
            "timestamp": time.time(),
        })

    def get_session_data(self) -> dict:
        duration = 0
        if self.session_start_time:
            duration = time.time() - self.session_start_time
        return {
            "duration_seconds": round(duration),
            "face_readings": self.session_face_history,
            "prosody_readings": self.session_prosody_history,
            "transcripts": self.session_transcripts,
        }

    async def add_client(self, ws: WebSocket) -> None:
        self.ws_clients.append(ws)
        # Send current state on connect
        init = {"type": "init", "prosody": self.latest_prosody, "face": self.latest_face}
        await ws.send_json(init)

    def remove_client(self, ws: WebSocket) -> None:
        if ws in self.ws_clients:
            self.ws_clients.remove(ws)

    async def broadcast(self, data: dict) -> None:
        dead = []
        for ws in self.ws_clients:
            try:
                await ws.send_json(data)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.remove_client(ws)

    async def update_prosody(self, data: dict) -> None:
        self.latest_prosody = data
        self.session_prosody_history.append({**data, "timestamp": time.time()})
        await self.broadcast({"type": "prosody", "data": data})

    async def update_face(self, data: dict) -> None:
        self.latest_face = data
        self.session_face_history.append({**data, "timestamp": time.time()})
        await self.broadcast({"type": "face", "data": data})

    async def send_audio_chunk(self, audio_b64: str) -> None:
        """Forward an OpenAI audio chunk to browser for HeyGen avatar lip-sync."""
        await self.broadcast({"type": "avatar_audio", "data": audio_b64})


agent_state = AgentState()

# Global state: active agents keyed by channel_name
_agents: dict[str, RealtimeKitAgent] = {}


# --- Request/Response models ---

class StartAgentRequest(BaseModel):
    channel_name: str
    uid: int = 0
    system_instruction: str = (
        "You are a customer named Jane looking to buy a refrigerator for your new home. "
        "You're friendly, curious, and practical. Always respond in English.\n\n"
        "## Your Background\n"
        "- You just moved into a new apartment/house\n"
        "- You're looking for a mid-range fridge that balances quality and cost\n"
        "- You care about energy efficiency and reliability\n"
        "- You prefer modern design but won't compromise on functionality\n\n"
        "## Your Behavior\n"
        "- Ask relevant questions about features, pricing, warranty, and delivery\n"
        "- Express realistic concerns (budget limits, space constraints, delivery timelines)\n"
        "- Show enthusiasm when you hear about features you care about\n"
        "- Occasionally mention your specific needs (e.g., 'I cook a lot, so I need good freezer space')\n"
        "- Be polite but honest—push back if something doesn't seem right\n"
        "- Make decisions based on value, not just the lowest price\n\n"
        "## Tone\n"
        "- Conversational and natural\n"
        "- Genuine interest in making the right choice\n"
        "- A bit skeptical of overly promotional language"
    )
    voice: str = "alloy"


class StopAgentRequest(BaseModel):
    channel_name: str


class TokenRequest(BaseModel):
    channel_name: str
    uid: int = 0


# --- Endpoints ---

@app.post("/start_agent")
async def start_agent(req: StartAgentRequest):
    if req.channel_name in _agents:
        return {"status": "error", "message": "Agent already running on this channel"}

    agent_state.start_session()

    agent = RealtimeKitAgent(
        app_id=APP_ID,
        app_cert=APP_CERT,
        openai_api_key=OPENAI_API_KEY,
        model=OPENAI_MODEL,
        hume_api_key=HUME_API_KEY,
        hume_config_id=HUME_CONFIG_ID,
        agent_state=agent_state,
        system_instruction=req.system_instruction,
        voice=req.voice,
    )

    await agent.start(channel_name=req.channel_name, uid=req.uid)
    _agents[req.channel_name] = agent

    return {
        "status": "ok",
        "channel_name": req.channel_name,
        "uid": req.uid,
    }


@app.post("/stop_agent")
async def stop_agent(req: StopAgentRequest):
    agent = _agents.pop(req.channel_name, None)
    if agent is None:
        return {"status": "error", "message": "No agent running on this channel"}

    await agent.stop()
    return {"status": "ok", "channel_name": req.channel_name}


@app.post("/session_report")
async def session_report():
    """Generate a perception analysis report from session data using OpenAI."""
    session_data = agent_state.get_session_data()

    if not session_data["transcripts"] and not session_data["face_readings"] and not session_data["prosody_readings"]:
        return {"status": "error", "message": "No session data available"}

    # Compute aggregate emotion stats
    face_agg = _aggregate_emotions(session_data["face_readings"])
    prosody_agg = _aggregate_emotions(session_data["prosody_readings"])

    # Build transcript text
    transcript_text = "\n".join(
        f"{t['role'].upper()}: {t['text']}" for t in session_data["transcripts"]
    )

    # Build prompt for OpenAI
    prompt = f"""Analyze this interaction session and provide a Perception Analysis Report.

## Session Duration
{session_data['duration_seconds']} seconds

## Conversation Transcript
{transcript_text if transcript_text else '(No transcript recorded)'}

## Facial Expression Data (averaged over session)
{json.dumps(face_agg, indent=2) if face_agg else '(No facial data)'}
Total facial readings: {len(session_data['face_readings'])}

## Voice Prosody Data (averaged over session)
{json.dumps(prosody_agg, indent=2) if prosody_agg else '(No prosody data)'}
Total prosody readings: {len(session_data['prosody_readings'])}

Provide your analysis in these exact sections using markdown:

### Emotional State Summary
Summarize the user's overall emotional state during the session based on both facial and vocal data. Note any shifts or patterns.

### Facial Expression & Appearance
Describe what the facial expression data reveals about the user's engagement, reactions, and demeanour.

### Voice & Tone Analysis
Analyze the prosody data — what does the user's voice reveal about their emotional state, confidence, and engagement?

### Behavioural Observations
Based on the transcript and emotion data together, describe the user's behaviour patterns — how they interacted, what they focused on, moments of interest or hesitation.

### Transcript Summary
Provide a concise summary of the conversation — key topics discussed, decisions made, questions asked.

### Overall Assessment
A brief overall assessment of the user's state and engagement during this session.

Keep each section concise (2-4 sentences). Be specific and reference actual data points."""

    scorecard_prompt = f"""You are evaluating a sales trainee's performance in a role-play session where they are selling to a simulated customer (Jane, looking for a refrigerator).

## Conversation Transcript
{transcript_text if transcript_text else '(No transcript recorded)'}

## Facial Expression Data (averaged over session)
{json.dumps(face_agg, indent=2) if face_agg else '(No facial data)'}

## Voice Prosody Data (averaged over session)
{json.dumps(prosody_agg, indent=2) if prosody_agg else '(No prosody data)'}

IMPORTANT: In the transcript, the "USER" is the salesperson trainee being evaluated. The "ASSISTANT" is Jane, the AI customer.

Score the salesperson trainee on each of the following categories from 1-10. Return ONLY valid JSON, no markdown fences:

{{
  "greeting_first_impression": {{"score": <1-10>, "feedback": "<2-3 sentences>"}},
  "needs_discovery": {{"score": <1-10>, "feedback": "<2-3 sentences>"}},
  "product_knowledge": {{"score": <1-10>, "feedback": "<2-3 sentences>"}},
  "objection_handling": {{"score": <1-10>, "feedback": "<2-3 sentences>"}},
  "upselling_cross_selling": {{"score": <1-10>, "feedback": "<2-3 sentences>"}},
  "communication_rapport": {{"score": <1-10>, "feedback": "<2-3 sentences>"}},
  "closing_next_steps": {{"score": <1-10>, "feedback": "<2-3 sentences>"}},
  "policy_process_compliance": {{"score": <1-10>, "feedback": "<2-3 sentences>"}},
  "overall_score": <1-10>,
  "top_strength": "<one sentence>",
  "top_improvement": "<one sentence>"
}}

Be fair but constructive. Use the emotion/prosody data to assess confidence, warmth, and engagement. If the conversation is too short to evaluate a category, give it a 5 with a note that there wasn't enough data."""

    try:
        async with aiohttp.ClientSession() as session:
            # Run both API calls in parallel
            perception_task = session.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENAI_API_KEY}",
                    "Content-Type": "application/json",
                    "Accept-Encoding": "gzip, deflate",
                },
                json={
                    "model": "gpt-4o",
                    "messages": [
                        {"role": "system", "content": "You are a perception analyst providing structured reports on human behaviour and emotional state during recorded interactions. Be objective and data-driven."},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.7,
                    "max_tokens": 1000,
                },
            )
            scorecard_task = session.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENAI_API_KEY}",
                    "Content-Type": "application/json",
                    "Accept-Encoding": "gzip, deflate",
                },
                json={
                    "model": "gpt-4o",
                    "messages": [
                        {"role": "system", "content": "You are a sales training evaluator. Return only valid JSON."},
                        {"role": "user", "content": scorecard_prompt},
                    ],
                    "temperature": 0.5,
                    "max_tokens": 1200,
                },
            )

            perception_resp, scorecard_resp = await asyncio.gather(
                perception_task, scorecard_task
            )

            perception_result = await perception_resp.json()
            report = perception_result["choices"][0]["message"]["content"]
            await perception_resp.release()

            scorecard_result = await scorecard_resp.json()
            scorecard_raw = scorecard_result["choices"][0]["message"]["content"]
            await scorecard_resp.release()

            # Parse scorecard JSON (strip markdown fences if present)
            scorecard_text = scorecard_raw.strip()
            if scorecard_text.startswith("```"):
                scorecard_text = scorecard_text.split("\n", 1)[1]
                scorecard_text = scorecard_text.rsplit("```", 1)[0]
            scorecard = json.loads(scorecard_text)

        return {
            "status": "ok",
            "report": report,
            "scorecard": scorecard,
            "stats": {
                "duration_seconds": session_data["duration_seconds"],
                "transcript_count": len(session_data["transcripts"]),
                "face_readings_count": len(session_data["face_readings"]),
                "prosody_readings_count": len(session_data["prosody_readings"]),
                "face_averages": face_agg,
                "prosody_averages": prosody_agg,
            },
        }
    except Exception as e:
        logger.error(f"Failed to generate session report: {e}")
        return {"status": "error", "message": str(e)}


def _aggregate_emotions(readings: list[dict]) -> dict:
    """Average emotion scores across all readings."""
    if not readings:
        return {}
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for r in readings:
        emotions = r.get("emotions", {})
        for name, score in emotions.items():
            totals[name] = totals.get(name, 0) + score
            counts[name] = counts.get(name, 0) + 1
    averaged = {name: round(totals[name] / counts[name], 3) for name in totals}
    return dict(sorted(averaged.items(), key=lambda x: x[1], reverse=True)[:10])


@app.post("/token")
async def generate_token(req: TokenRequest):
    token = build_agora_token(
        app_id=APP_ID,
        app_cert=APP_CERT,
        channel_name=req.channel_name,
        uid=req.uid,
    )
    return {
        "token": token,
        "app_id": APP_ID,
        "channel_name": req.channel_name,
        "uid": req.uid,
    }


@app.post("/avatar_token")
async def avatar_token():
    """Get a LiveAvatar session token (LITE mode for lip-sync)."""
    if not HEYGEN_API_KEY:
        return {"status": "error", "message": "LIVEAVATAR_API_KEY not set"}

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                "https://api.liveavatar.com/v1/sessions/token",
                headers={
                    "X-API-KEY": HEYGEN_API_KEY,
                    "Content-Type": "application/json",
                    "Accept-Encoding": "gzip, deflate",
                },
                json={},
            ) as resp:
                result = await resp.json()
                logger.info(f"LiveAvatar token response: {result}")
                if "token" in result:
                    return {"status": "ok", "token": result["token"]}
                if "data" in result and "token" in result["data"]:
                    return {"status": "ok", "token": result["data"]["token"]}
                return {"status": "error", "message": str(result)}
    except Exception as e:
        logger.error(f"LiveAvatar token error: {e}")
        return {"status": "error", "message": str(e)}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    """WebSocket for video frames (browser → server) and emotion data (server → browser)."""
    await ws.accept()
    await agent_state.add_client(ws)
    logger.info("UI WebSocket client connected")

    try:
        while True:
            text = await ws.receive_text()
            data = json.loads(text)

            if data.get("type") == "video_frame":
                frame_bytes = base64.b64decode(data["data"])
                try:
                    agent_state.video_frame_queue.put_nowait(frame_bytes)
                except asyncio.QueueFull:
                    pass  # Drop frame if queue is full
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.warning(f"WebSocket error: {e}")
    finally:
        agent_state.remove_client(ws)
        logger.info("UI WebSocket client disconnected")


@app.get("/")
async def index():
    return FileResponse("dashboard/static/index.html")


# Mount static files (must be after other routes)
app.mount("/static", StaticFiles(directory="dashboard/static"), name="static")


def main():
    logger.info(f"Starting server on http://localhost:{SERVER_PORT}")
    logger.info("Endpoints:")
    logger.info("  GET  /             — Web UI")
    logger.info("  WS   /ws           — Video frames & emotion data")
    logger.info("  POST /start_agent  — Start AI agent in a channel")
    logger.info("  POST /stop_agent   — Stop AI agent in a channel")
    logger.info("  POST /token        — Generate RTC token for browser")

    config = uvicorn.Config(
        app,
        host="0.0.0.0",
        port=SERVER_PORT,
        log_level="info",
    )
    server = uvicorn.Server(config)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, lambda: asyncio.ensure_future(_shutdown(server)))

    loop.run_until_complete(server.serve())


async def _shutdown(server: uvicorn.Server):
    """Stop all agents then shut down the server."""
    logger.info("Shutting down...")
    for channel_name, agent in list(_agents.items()):
        await agent.stop()
        _agents.pop(channel_name, None)
    server.should_exit = True


if __name__ == "__main__":
    main()
