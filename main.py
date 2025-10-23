#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Podcast player with Q&A using WebRTC transport."""

import asyncio
import os

from dotenv import load_dotenv
from loguru import logger
from pydub import AudioSegment

from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import EndFrame, LLMMessagesFrame, OutputAudioRawFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi import RTVIConfig, RTVIObserver, RTVIProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import BaseTransport, TransportParams

load_dotenv(override=True)


class PodcastPlayer:
    """Controls podcast playback with stop/restart and segment playback."""

    def __init__(self, audio_frames, transport_output, frame_duration_ms=100):
        self.audio_frames = audio_frames
        self.transport_output = transport_output  # Queue directly to output, bypass STT
        self.frame_duration_ms = frame_duration_ms  # Duration of each frame in milliseconds
        self.current_index = 0
        self.is_playing = False
        self._playback_task = None
        self._segment_task = None  # Track segment playback separately

    async def start_playback(self):
        """Start or restart the playback loop from current position."""
        if self.is_playing:
            logger.warning("Already playing, ignoring start request")
            return

        self.is_playing = True
        self._playback_task = asyncio.create_task(self._playback_loop())
        logger.info(f"Started playback from frame {self.current_index}/{len(self.audio_frames)}")

    async def _playback_loop(self):
        """Send frames one at a time to minimize buffering."""
        while self.is_playing and self.current_index < len(self.audio_frames):
            # Send ONE frame at a time DIRECTLY to output (bypasses STT)
            frame = self.audio_frames[self.current_index]
            await self.transport_output.process_frame(frame, FrameDirection.DOWNSTREAM)
            self.current_index += 1

            # Sleep for the duration of one frame (~100ms at 24kHz with 4800 byte chunks)
            # This prevents buffer buildup
            await asyncio.sleep(0.1)

        if self.current_index >= len(self.audio_frames):
            logger.info("Podcast playback complete")
        else:
            logger.info(f"Playback stopped at frame {self.current_index}/{len(self.audio_frames)}")

    async def stop_playback(self):
        """Stop playback, saving current position."""
        if not self.is_playing:
            logger.warning("Not playing, ignoring stop request")
            return

        self.is_playing = False
        if self._playback_task:
            self._playback_task.cancel()
            try:
                await self._playback_task
            except asyncio.CancelledError:
                pass

        logger.info(f"Stopped at frame {self.current_index}/{len(self.audio_frames)}")

    def shutdown(self):
        """Completely shutdown the player."""
        self.is_playing = False
        if self._playback_task:
            self._playback_task.cancel()

    async def play_segment(self, start_seconds: float, end_seconds: float):
        """Play a specific segment of the podcast.

        Args:
            start_seconds: Start time in seconds
            end_seconds: End time in seconds
        """
        # Cancel any existing segment playback
        if self._segment_task and not self._segment_task.done():
            logger.info("Stopping previous segment playback")
            self._segment_task.cancel()
            try:
                await self._segment_task
            except asyncio.CancelledError:
                pass

        # Start new segment playback
        self._segment_task = asyncio.create_task(
            self._play_segment_internal(start_seconds, end_seconds)
        )

    async def _play_segment_internal(self, start_seconds: float, end_seconds: float):
        """Internal method to actually play the segment."""
        # Convert seconds to frame indices
        start_frame = int((start_seconds * 1000) / self.frame_duration_ms)
        end_frame = int((end_seconds * 1000) / self.frame_duration_ms)

        # Clamp to valid range
        start_frame = max(0, min(start_frame, len(self.audio_frames) - 1))
        end_frame = max(start_frame, min(end_frame, len(self.audio_frames)))

        logger.info(
            f"Playing segment: {start_seconds}s to {end_seconds}s (frames {start_frame} to {end_frame})"
        )

        try:
            # Play the segment
            for frame_idx in range(start_frame, end_frame):
                frame = self.audio_frames[frame_idx]
                await self.transport_output.process_frame(frame, FrameDirection.DOWNSTREAM)
                await asyncio.sleep(self.frame_duration_ms / 1000.0)

            logger.info(f"Finished playing segment")
        except asyncio.CancelledError:
            logger.info(f"Segment playback cancelled")
            raise

    async def stop_segment_playback(self):
        """Stop any currently playing segment."""
        if self._segment_task and not self._segment_task.done():
            logger.info("Stopping segment playback")
            self._segment_task.cancel()
            try:
                await self._segment_task
            except asyncio.CancelledError:
                pass
            return True
        else:
            logger.info("No segment currently playing")
            return False


async def run_podcast(transport: BaseTransport, runner_args: RunnerArguments):
    """Play podcast through web transport with Q&A capability."""

    # Load and convert MP3 to PCM
    podcast_file = ".data/podcast-how-we-shape-our-days.mp3"
    logger.info(f"Loading {podcast_file}")

    audio = AudioSegment.from_mp3(podcast_file)
    audio = audio.set_channels(1)  # Mono
    audio = audio.set_frame_rate(24000)  # 24kHz sample rate
    audio = audio.set_sample_width(2)  # 16-bit

    # Get raw audio bytes
    audio_bytes = audio.raw_data
    sample_rate = audio.frame_rate
    channels = audio.channels

    logger.info(f"Loaded {len(audio_bytes)} bytes, {sample_rate}Hz, {channels} channel(s)")

    # Create Q&A services
    stt = DeepgramSTTService(api_key=os.getenv("DEEPGRAM_API_KEY"))
    tts = ElevenLabsTTSService(
        api_key=os.getenv("ELEVENLABS_API_KEY"),
        voice_id="NNl6r8mD7vthiJatiJt1",
        model="eleven_flash_v2_5",
    )
    llm = OpenAILLMService(api_key=os.getenv("OPENAI_API_KEY"))

    # Prepare frames (needed before creating podcast player)
    chunk_size = 4800  # About 100ms of audio at 24kHz
    frames_to_queue = []

    for i in range(0, len(audio_bytes), chunk_size):
        chunk = audio_bytes[i : i + chunk_size]
        frame = OutputAudioRawFrame(audio=chunk, sample_rate=sample_rate, num_channels=channels)
        frames_to_queue.append(frame)

    # Add end frame
    frames_to_queue.append(EndFrame())

    logger.info(f"Prepared {len(frames_to_queue)} audio frames")

    # Create podcast player - queue directly to output to bypass STT
    player = PodcastPlayer(frames_to_queue, transport.output())

    # Define the play_podcast_segment function
    play_segment_function = FunctionSchema(
        name="play_podcast_segment",
        description="Play a segment of the podcast from start time to end time. Times are in seconds.",
        properties={
            "start_seconds": {
                "type": "number",
                "description": "Start time in seconds (e.g., 0 for beginning, 30 for 30 seconds in)",
            },
            "end_seconds": {
                "type": "number",
                "description": "End time in seconds (e.g., 60 for one minute)",
            },
        },
        required=["start_seconds", "end_seconds"],
    )

    # Define the stop_podcast function
    stop_podcast_function = FunctionSchema(
        name="stop_podcast",
        description="Stop the currently playing podcast segment.",
        properties={},
        required=[],
    )

    # Create tools schema
    tools = ToolsSchema(standard_tools=[play_segment_function, stop_podcast_function])

    # Load podcast transcript
    transcript_path = "transcript.md"
    try:
        with open(transcript_path, "r") as f:
            transcript_content = f.read()
        logger.info(f"Loaded transcript from {transcript_path}")
    except FileNotFoundError:
        logger.warning(f"Transcript file not found: {transcript_path}")
        transcript_content = "Transcript not available."

    # Set up conversation messages with tool support
    messages = [
        {
            "role": "system",
            "content": f"""You are a helpful AI podcast assistant. You can play and stop segments of the podcast for the user.

When the user asks to play the podcast or a specific part, use the play_podcast_segment function:
- If they say "play the podcast", start from 0 seconds and play a reasonable amount (like 30-60 seconds)
- If they specify times, use those exact times
- DO NOT speak or confirm anything - just call the tool silently. The tool result will inform the user.

When the user asks to stop, use the stop_podcast function.
- DO NOT speak - just call the tool silently.

Here is an example message sequence:
- User: play the podcast from 2 minutes in
- You: calling play_podcast_segment(120, 150)

n.b. that you did not say anything to the user. You just called the tool silently. If you feel the need to respond to the user just say "done". And nothing more.

You can answer questions about the podcast content. Here is the transcript:

---
{transcript_content}
---

When answering questions about the podcast, be conversational and helpful. You don't have timestamps, so you can't direct users to specific times, but you can summarize and quote from the transcript.""",
        },
    ]

    # Register the function handlers
    async def handle_play_segment(params: FunctionCallParams):
        start_seconds = params.arguments.get("start_seconds", 0)
        end_seconds = params.arguments.get("end_seconds", 30)

        logger.info(f"Function called: play_podcast_segment({start_seconds}, {end_seconds})")

        # Play the segment
        await player.play_segment(start_seconds, end_seconds)

        # Return result
        await params.result_callback(
            {
                "status": "success",
                "message": f"Playing podcast from {start_seconds}s to {end_seconds}s",
            }
        )

    async def handle_stop_podcast(params: FunctionCallParams):
        logger.info("Function called: stop_podcast()")

        # Stop the segment
        was_playing = await player.stop_segment_playback()

        # Return result
        if was_playing:
            await params.result_callback({"status": "success", "message": "Podcast stopped"})
        else:
            await params.result_callback({"status": "info", "message": "No podcast was playing"})

    llm.register_function("play_podcast_segment", handle_play_segment)
    llm.register_function("stop_podcast", handle_stop_podcast)

    # Create RTVI processor
    rtvi = RTVIProcessor(config=RTVIConfig(config=[]))

    # Create LLM context with tools
    from pipecat.services.openai import OpenAILLMContext

    context = OpenAILLMContext(messages=messages, tools=tools)
    context_aggregator = llm.create_context_aggregator(context)

    # Create pipeline with Q&A capability
    pipeline = Pipeline(
        [
            transport.input(),  # User microphone
            rtvi,
            stt,  # Speech to text
            context_aggregator.user(),  # Add user message to history
            llm,  # Generate response (with tool calling)
            tts,  # Text to speech
            transport.output(),  # Output to browser
            context_aggregator.assistant(),  # Add assistant message to history
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        observers=[RTVIObserver(rtvi)],
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected - ready for podcast playback via voice commands")
        logger.info("Try saying: 'Play the podcast', 'Play from 10 to 30 seconds', or 'Stop'")

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        player.shutdown()
        await task.cancel()

    @transport.event_handler("on_app_message")
    async def on_app_message(transport, message, sender):
        """Handle messages from the web UI (for future spacebar support)."""
        logger.info(f"Received app message: {message}")

        if message.get("action") == "stop":
            await player.stop_playback()
        elif message.get("action") == "start":
            await player.start_playback()

    # Run the pipeline
    runner = PipelineRunner(handle_sigint=runner_args.handle_sigint)
    await runner.run(task)


async def bot(runner_args: RunnerArguments):
    """Main entry point."""
    from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
    from pipecat.audio.vad.silero import SileroVADAnalyzer
    from pipecat.audio.vad.vad_analyzer import VADParams
    from pipecat.transports.daily.transport import DailyParams

    transport_params = {
        "daily": lambda: DailyParams(
            audio_in_enabled=True,  # Enable microphone for Q&A
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
            turn_analyzer=LocalSmartTurnAnalyzerV3(),
        ),
        "webrtc": lambda: TransportParams(
            audio_in_enabled=True,  # Enable microphone for Q&A
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
            turn_analyzer=LocalSmartTurnAnalyzerV3(),
        ),
    }

    transport = await create_transport(runner_args, transport_params)
    await run_podcast(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
