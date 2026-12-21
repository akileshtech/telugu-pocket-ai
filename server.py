import asyncio
import os
import traceback
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from google import genai
from google.genai import types

app = FastAPI()

# Pin v1beta because google-genai >= 3.0.0 defaults to v1 (Live API needs v1beta)
client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options={"api_version": "v1beta"},
)

# If gemini-live-1 is busy or unavailable, you can swap this to "gemini-3.8-live"
LIVE_MODEL = "gemini-live-1"


@app.get("/")
async def home():
    return {"status": "Bujji Live WebSocket server is running!"}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    print("ESP32 connected to /ws")

    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=(
            "You are Bujji, a fast pocket voice assistant. "
            "Reply in the same language the user speaks (Telugu or English) "
            "in one short, natural sentence."
        ),
    )

    first_connect = True
    try:
        while True:
            first_audio = None
            if not first_connect:
                # Stay quietly connected to ESP32 until the next tap wakes Gemini
                while True:
                    msg = await ws.receive()
                    if msg["type"] == "websocket.disconnect":
                        raise WebSocketDisconnect()
                    if msg.get("text") == "START":
                        break
                    if msg.get("bytes"):
                        first_audio = msg["bytes"]
                        break
            first_connect = False

            async with client.aio.live.connect(model=LIVE_MODEL, config=config) as session:
                print("Gemini Live session opened")
                if first_audio:
                    await session.send_realtime_input(
                        audio=types.Blob(data=first_audio, mime_type="audio/pcm;rate=16000")
                    )

                async def esp32_to_gemini():
                    while True:
                        message = await ws.receive()
                        if message["type"] == "websocket.disconnect":
                            raise WebSocketDisconnect()
                        if message.get("bytes"):
                            await session.send_realtime_input(
                                audio=types.Blob(
                                    data=message["bytes"],
                                    mime_type="audio/pcm;rate=16000",
                                )
                            )
                        elif message.get("text") == "END":
                            # End turn immediately instead of waiting for silence
                            await session.send_realtime_input(audio_stream_end=True)

                async def gemini_to_esp32():
                    while True:
                        got_any = False
                        # session.receive() yields one turn and stops, so loop it
                        async for response in session.receive():
                            got_any = True
                            sc = response.server_content
                            if sc and sc.model_turn:
                                for part in sc.model_turn.parts:
                                    if part.inline_data and part.inline_data.data:
                                        await ws.send_bytes(part.inline_data.data)
                            if sc and sc.turn_complete:
                                await ws.send_text("DONE")
                        if not got_any:
                            break

                task_in = asyncio.create_task(esp32_to_gemini())
                task_out = asyncio.create_task(gemini_to_esp32())

                done, pending = await asyncio.wait(
                    {task_in, task_out},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

                for task in done:
                    exc = task.exception()
                    if isinstance(exc, WebSocketDisconnect):
                        print("ESP32 disconnected")
                        return
                    if exc:
                        print("Gemini session closed, waiting for next tap:", repr(exc))

    except WebSocketDisconnect:
        print("ESP32 disconnected")
    except Exception:
        traceback.print_exc()
