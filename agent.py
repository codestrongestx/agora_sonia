"""RealtimeKitAgent — bridges Agora RTC audio with OpenAI Realtime API,
plus Hume AI for facial expression and voice prosody analysis."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os

import aiohttp
from agora_realtime_ai_api.rtc import Channel, ChatMessage, RtcEngine, RtcOptions

import struct

from hume_analysis import ExpressionAnalyzer, ProsodyAnalyzer

logger = logging.getLogger("agent")


def downsample_pcm16(data: bytes, from_rate: int = 24000, to_rate: int = 16000) -> bytes:
    """Downsample PCM16 mono audio by simple decimation."""
    samples = struct.unpack(f"<{len(data) // 2}h", data)
    ratio = from_rate / to_rate  # 1.5
    out = []
    pos = 0.0
    while int(pos) < len(samples):
        out.append(samples[int(pos)])
        pos += ratio
    return struct.pack(f"<{len(out)}h", *out)

# OpenAI Realtime API WebSocket endpoint
OPENAI_REALTIME_URL = "wss://api.openai.com/v1/realtime"


class RealtimeKitAgent:
    """Joins an Agora channel, streams user audio to OpenAI Realtime API,
    and pushes OpenAI's audio responses back into the channel.
    Also runs Hume facial expression and prosody analysis."""

    def __init__(
        self,
        *,
        app_id: str,
        app_cert: str,
        openai_api_key: str,
        model: str = "gpt-4o-realtime-preview",
        hume_api_key: str = "",
        hume_config_id: str = "",
        agent_state=None,
        system_instruction: str = "You are a helpful voice assistant. Always respond in English.",
        voice: str = "alloy",
    ):
        self.engine = RtcEngine(appid=app_id, appcert=app_cert)
        self.openai_api_key = openai_api_key
        self.model = model
        self.hume_api_key = hume_api_key
        self.hume_config_id = hume_config_id
        self.agent_state = agent_state
        self.system_instruction = system_instruction
        self.voice = voice

        self.channel: Channel | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._session: aiohttp.ClientSession | None = None
        self._running = False
        self._tasks: list[asyncio.Task] = []

        # Hume analyzers
        self._expression: ExpressionAnalyzer | None = None
        self._prosody: ProsodyAnalyzer | None = None

    async def start(self, channel_name: str, uid: int = 0) -> None:
        """Connect to Agora, OpenAI, and Hume, then start all loops."""
        logger.info(f"Starting agent on channel={channel_name} uid={uid}")

        # 1. Join Agora channel
        options = RtcOptions(
            channel_name=channel_name,
            uid=uid,
            sample_rate=24000,
            channels=1,
        )
        self.channel = self.engine.create_channel(options)
        await self.channel.connect()
        logger.info("Connected to Agora channel")

        # 2. Connect to OpenAI Realtime API
        self._session = aiohttp.ClientSession()
        headers = {
            "Authorization": f"Bearer {self.openai_api_key}",
            "OpenAI-Beta": "realtime=v1",
        }
        url = f"{OPENAI_REALTIME_URL}?model={self.model}"
        self._ws = await self._session.ws_connect(url, headers=headers)
        logger.info("Connected to OpenAI Realtime API")

        # 3. Configure the OpenAI session
        await self._configure_session()

        # 4. Start processing loops
        self._running = True
        self._tasks = [
            asyncio.create_task(self._rtc_to_model()),
            asyncio.create_task(self._model_to_rtc()),
        ]

        # 5. Start Hume analyzers if API key is available
        if self.hume_api_key:
            # Expression analyzer (facial emotions from video frames)
            self._expression = ExpressionAnalyzer(
                api_key=self.hume_api_key,
                frame_queue=self.agent_state.video_frame_queue,
                on_result=self._on_face_result,
            )
            self._tasks.append(asyncio.create_task(self._expression.run()))

            # Prosody analyzer (voice emotions from audio)
            self._prosody = ProsodyAnalyzer(
                api_key=self.hume_api_key,
                on_result=self._on_prosody_result,
            )
            self._tasks.append(asyncio.create_task(self._prosody.run()))

            logger.info("Hume analyzers started (expression + prosody)")
        else:
            logger.warning("HUME_API_KEY not set — skipping expression/prosody analysis")

        logger.info("Agent loops started")

    async def _configure_session(self) -> None:
        """Send session.update to configure OpenAI Realtime session."""
        config = {
            "type": "session.update",
            "session": {
                "modalities": ["text", "audio"],
                "instructions": self.system_instruction,
                "voice": self.voice,
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
                "input_audio_transcription": {"model": "whisper-1"},
                "turn_detection": {
                    "type": "server_vad",
                    "threshold": 0.5,
                    "prefix_padding_ms": 300,
                    "silence_duration_ms": 500,
                },
            },
        }
        await self._ws.send_json(config)
        logger.info("OpenAI session configured")

    async def _rtc_to_model(self) -> None:
        """Read audio frames from Agora users and forward to OpenAI + Hume prosody."""
        logger.info("rtc_to_model loop started — waiting for users")

        subscribed_users: set[int] = set()

        while self._running:
            # Check for new users to subscribe to
            for user_id in list(self.channel.remote_users.keys()):
                if user_id not in subscribed_users:
                    try:
                        await self.channel.subscribe_audio(user_id)
                        subscribed_users.add(user_id)
                        logger.info(f"Subscribed to audio from user {user_id}")
                    except Exception as e:
                        logger.warning(f"Failed to subscribe to user {user_id}: {e}")

            # Read audio from all subscribed users
            for user_id in list(subscribed_users):
                audio_stream = self.channel.get_audio_frames(user_id)
                if audio_stream is None:
                    continue

                try:
                    frame = audio_stream.queue.get_nowait()
                    if frame is None:
                        subscribed_users.discard(user_id)
                        continue

                    # Forward PCM audio to OpenAI as base64
                    audio_b64 = base64.b64encode(frame.data).decode("utf-8")
                    await self._ws.send_json({
                        "type": "input_audio_buffer.append",
                        "audio": audio_b64,
                    })

                    # Also feed audio to Hume prosody analyzer (downsample 24kHz → 16kHz)
                    if self._prosody:
                        pcm16k = downsample_pcm16(bytes(frame.data))
                        await self._prosody.feed_audio(pcm16k)

                except asyncio.QueueEmpty:
                    pass
                except Exception as e:
                    if self._running:
                        logger.warning(f"Error reading audio from user {user_id}: {e}")

            await asyncio.sleep(0.01)

    async def _model_to_rtc(self) -> None:
        """Read responses from OpenAI and push audio back to Agora."""
        logger.info("model_to_rtc loop started")

        async for msg in self._ws:
            if not self._running:
                break

            if msg.type == aiohttp.WSMsgType.TEXT:
                event = json.loads(msg.data)
                event_type = event.get("type", "")

                if event_type == "response.audio.delta":
                    audio_bytes = base64.b64decode(event["delta"])
                    await self.channel.push_audio_frame(audio_bytes)
                    # Forward audio to browser for HeyGen avatar lip-sync
                    if self.agent_state:
                        await self.agent_state.send_audio_chunk(event["delta"])

                elif event_type == "response.audio_transcript.done":
                    transcript = event.get("transcript", "")
                    if transcript:
                        logger.info(f"Assistant: {transcript}")
                        if self.agent_state:
                            self.agent_state.add_transcript("assistant", transcript)
                        await self.channel.chat.send_message(
                            ChatMessage(
                                message=json.dumps({
                                    "role": "assistant",
                                    "text": transcript,
                                }),
                                msg_id="transcript",
                            )
                        )

                elif event_type == "conversation.item.input_audio_transcription.completed":
                    transcript = event.get("transcript", "")
                    if transcript:
                        logger.info(f"User: {transcript}")
                        if self.agent_state:
                            self.agent_state.add_transcript("user", transcript)
                        await self.channel.chat.send_message(
                            ChatMessage(
                                message=json.dumps({
                                    "role": "user",
                                    "text": transcript,
                                }),
                                msg_id="transcript",
                            )
                        )

                elif event_type == "error":
                    logger.error(f"OpenAI error: {event.get('error', {})}")

                elif event_type == "session.created":
                    logger.info("OpenAI session created")

                elif event_type == "session.updated":
                    logger.info("OpenAI session updated")

            elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                logger.warning(f"OpenAI WebSocket closed: {msg.type}")
                break

    async def _on_face_result(self, data: dict) -> None:
        """Expression Measurement result → broadcast to UI."""
        if self.agent_state:
            await self.agent_state.update_face(data)

    async def _on_prosody_result(self, data: dict) -> None:
        """Prosody analysis result → broadcast to UI."""
        if self.agent_state:
            await self.agent_state.update_prosody(data)

    async def stop(self) -> None:
        """Gracefully shut down the agent."""
        logger.info("Stopping agent...")
        self._running = False

        for task in self._tasks:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        if self._expression:
            self._expression.stop()

        if self._prosody:
            self._prosody.stop()

        if self._ws and not self._ws.closed:
            await self._ws.close()

        if self._session and not self._session.closed:
            await self._session.close()

        if self.channel:
            await self.channel.disconnect()

        self.engine.destroy()
        logger.info("Agent stopped")

    async def wait(self) -> None:
        """Wait for the agent tasks to complete."""
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
