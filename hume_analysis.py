"""Hume AI analysis — facial expression measurement and voice prosody."""

import asyncio
import logging
import os
import tempfile
import time
import wave
from typing import Callable

from hume.client import AsyncHumeClient
from hume.expression_measurement.stream.stream.types.config import Config, StreamFace

logger = logging.getLogger("hume_analysis")


def extract_top_emotions(scores: dict, n: int = 5) -> dict:
    """Extract the top N emotions sorted by score."""
    sorted_emotions = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return {name: round(score, 3) for name, score in sorted_emotions[:n]}


class ExpressionAnalyzer:
    """Analyzes video frames via Hume Expression Measurement API.

    Runs as a single long-lived task that keeps the WebSocket open
    inside an `async with` block and reads frames from a queue.
    """

    def __init__(
        self,
        api_key: str,
        frame_queue: asyncio.Queue,
        on_result: Callable[[dict], asyncio.Future] | None = None,
    ):
        self.api_key = api_key
        self.frame_queue = frame_queue
        self.on_result = on_result
        self._client = AsyncHumeClient(api_key=api_key)
        self._tmp_dir = tempfile.mkdtemp(prefix="hume_frames_")
        self._running = False

    async def run(self) -> None:
        """Main loop: connect and process frames. Auto-reconnects."""
        self._running = True

        while self._running:
            try:
                logger.info("Connecting to Expression Measurement...")
                async with self._client.expression_measurement.stream.connect() as socket:
                    logger.info("Expression Measurement WebSocket connected")

                    while self._running:
                        try:
                            frame = await asyncio.wait_for(
                                self.frame_queue.get(), timeout=1.0
                            )
                        except asyncio.TimeoutError:
                            continue

                        # Write JPEG to temp file (API expects file path)
                        frame_path = os.path.join(self._tmp_dir, "frame.jpg")
                        with open(frame_path, "wb") as f:
                            f.write(frame)

                        config = Config(
                            face=StreamFace(
                                identify_faces=True,
                                min_face_size=60,
                            ),
                        )

                        result = await socket.send_file(
                            file_=frame_path, config=config
                        )
                        await self._process_result(result)

            except Exception as e:
                if self._running:
                    logger.warning(f"Expression Measurement error: {e}, reconnecting...")
                    await asyncio.sleep(2)

    async def _process_result(self, result) -> None:
        if not result or not hasattr(result, "face") or not result.face:
            return

        if not hasattr(result.face, "predictions") or not result.face.predictions:
            return

        for prediction in result.face.predictions:
            if not hasattr(prediction, "emotions") or not prediction.emotions:
                continue

            scores = {e.name: e.score for e in prediction.emotions}
            top = extract_top_emotions(scores)

            logger.info(
                f"Face: {' | '.join(f'{k} ({v:.2f})' for k, v in top.items())}"
            )

            if self.on_result:
                await self.on_result({"source": "face", "emotions": top})

    def stop(self):
        self._running = False


class ProsodyAnalyzer:
    """Analyzes voice prosody via Hume Expression Measurement API.

    Accumulates PCM16 audio into ~2-second WAV chunks, sends them to the
    Expression Measurement streaming API with prosody config, and extracts
    emotion scores from the response.
    """

    SAMPLE_RATE = 16000
    CHANNELS = 1
    SAMPLE_WIDTH = 2  # 16-bit
    CHUNK_DURATION = 2.0  # seconds of audio per analysis
    CHUNK_BYTES = int(SAMPLE_RATE * CHANNELS * SAMPLE_WIDTH * CHUNK_DURATION)

    def __init__(
        self,
        api_key: str,
        config_id: str | None = None,
        on_result: Callable[[dict], asyncio.Future] | None = None,
    ):
        self.api_key = api_key
        self.on_result = on_result
        self._client = AsyncHumeClient(api_key=api_key)
        self._audio_queue: asyncio.Queue[bytes] = asyncio.Queue()
        self._tmp_dir = tempfile.mkdtemp(prefix="hume_prosody_")
        self._running = False

    async def run(self) -> None:
        """Main loop: connect, accumulate audio, analyze prosody."""
        self._running = True

        while self._running:
            try:
                logger.info("Connecting to Expression Measurement for prosody...")
                async with self._client.expression_measurement.stream.connect() as socket:
                    logger.info("Prosody analyzer connected")

                    buffer = bytearray()

                    while self._running:
                        try:
                            data = await asyncio.wait_for(
                                self._audio_queue.get(), timeout=0.5
                            )
                            buffer.extend(data)
                        except asyncio.TimeoutError:
                            pass

                        # Send when we have enough audio
                        if len(buffer) >= self.CHUNK_BYTES:
                            chunk = bytes(buffer[: self.CHUNK_BYTES])
                            buffer = buffer[self.CHUNK_BYTES :]

                            # Write WAV file
                            wav_path = os.path.join(self._tmp_dir, "prosody.wav")
                            with wave.open(wav_path, "wb") as wf:
                                wf.setnchannels(self.CHANNELS)
                                wf.setsampwidth(self.SAMPLE_WIDTH)
                                wf.setframerate(self.SAMPLE_RATE)
                                wf.writeframes(chunk)

                            config = Config(prosody={})
                            result = await socket.send_file(
                                file_=wav_path, config=config
                            )
                            await self._process_result(result)

            except Exception as e:
                if self._running:
                    logger.warning(f"Prosody error: {e}, reconnecting...")
                    await asyncio.sleep(2)

    async def feed_audio(self, pcm_bytes: bytes) -> None:
        """Feed PCM16 16kHz audio for prosody analysis."""
        if self._running:
            try:
                self._audio_queue.put_nowait(pcm_bytes)
            except asyncio.QueueFull:
                pass

    async def _process_result(self, result) -> None:
        if not result or not hasattr(result, "prosody") or not result.prosody:
            return

        if not hasattr(result.prosody, "predictions") or not result.prosody.predictions:
            return

        for prediction in result.prosody.predictions:
            if not hasattr(prediction, "emotions") or not prediction.emotions:
                continue

            scores = {e.name: e.score for e in prediction.emotions}
            top = extract_top_emotions(scores)

            logger.info(
                f"Prosody: {' | '.join(f'{k} ({v:.2f})' for k, v in top.items())}"
            )

            if self.on_result:
                await self.on_result({
                    "source": "prosody",
                    "emotions": top,
                    "timestamp": time.time(),
                })

    def stop(self):
        self._running = False
