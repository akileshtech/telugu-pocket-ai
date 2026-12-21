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

# If gemini-live-1 is busy or unavailable, try "gemini-3.8-live"
LIVE_MODEL = "gemini-live-1"


@app.get("/")
async def home():
    return {"status": "Bujji Live WebSocket server is running!"}


async def safe_send_text(ws: WebSocket, msg: str):
    try:
        await ws.send_text(msg)
    except Exception:
        pass


async def run_one_turn(ws: WebSocket) -> bool:
    """Handle one press-and-hold utterance; return False if ESP32 disconnected."""
    audio_q: asyncio.Queue = asyncio.Queue()
    disconnected = False
    cancelled = False
    bytes_total = 0

    async def read_from_esp32():
        nonlocal disconnected, cancelled, bytes_total
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                disconnected = True
                await audio_q.put(("DISCONNECT", None))
                return
            data = msg.get("bytes")
            text = msg.get("text")
            if data:
                bytes_total += len(data)
                await audio_q.put(("AUDIO", data))
            elif text == "CANCEL":
                print(f"CANCEL received ({bytes_total} bytes)")
                cancelled = True
                await audio_q.put(("CANCEL", None))
                return
            elif text == "END":
                print(f"END received ({bytes_total} bytes)")
                await audio_q.put(("END", bytes_total))
                return

    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=(
            "You are Bujji, a fast pocket voice assistant. "
            "Reply in the same language the user speaks (Telugu or English) "
            "in one short, natural sentence."
        ),
    )

    reader_task = asyncio.create_task(read_from_esp32())

    try:
        async with client.aio.live.connect(model=LIVE_MODEL, config=config) as session:
            print("Gemini Live session opened")

            async def forward_audio():
                while True:
                    kind, payload = await audio_q.get()
                    if kind == "AUDIO":
                        await session.send_realtime_input(
                            audio=types.Blob(data=payload, mime_type="audio/pcm;rate=16000")
                        )
                    elif kind == "END":
                        if payload and payload > 0:
                            await session.send_realtime_input(audio_stream_end=True)
                        return
                    elif kind in ("CANCEL", "DISCONNECT"):
                        return

            async def forward_reply():
                sent_first = False
                got_complete = False
                async for response in session.receive():
                    if cancelled or disconnected:
                        return
                    sc = response.server_content
                    if sc and sc.model_turn:
                        for part in sc.model_turn.parts:
                            if part.inline_data and part.inline_data.data:
                                if not sent_first:
                                    print(f"First reply chunk: {len(part.inline_data.data)} bytes")
                                    sent_first = True
                                await ws.send_bytes(part.inline_data.data)
                    if sc and sc.turn_complete:
                        got_complete = True
                        print("Reply DONE")
                        await safe_send_text(ws, "DONE")
                        return
                if not got_complete and not cancelled and not disconnected:
                    print("Gemini ended without turn_complete")
                    await safe_send_text(ws, "ERR:Empty Gemini reply")

            fwd_in = asyncio.create_task(forward_audio())
            fwd_out = asyncio.create_task(forward_reply())

            done, pending = await asyncio.wait(
                {fwd_in, fwd_out},
                return_when=asyncio.FIRST_COMPLETED,
            )

            for t in done:
                exc = t.exception()
                if exc:
                    raise exc

            if disconnected or cancelled:
                for t in pending:
                    t.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                return not disconnected

            if fwd_out in pending:
                if bytes_total == 0:
                    fwd_out.cancel()
                    await asyncio.gather(fwd_out, return_exceptions=True)
                    await safe_send_text(ws, "ERR:No mic audio")
                else:
                    try:
                        await asyncio.wait_for(fwd_out, timeout=15.0)
                    except asyncio.TimeoutError:
                        print("Timed out waiting for Gemini reply")
                        fwd_out.cancel()
                        await asyncio.gather(fwd_out, return_exceptions=True)
                        await safe_send_text(ws, "ERR:Gemini timeout")

            if fwd_in in pending:
                fwd_in.cancel()
                await asyncio.gather(fwd_in, return_exceptions=True)

            return True

    except WebSocketDisconnect:
        return False
    except Exception as e:
        err_msg = f"{type(e).__name__}: {str(e)}"[:120]
        print("TURN ERROR:", err_msg)
        traceback.print_exc()
        await safe_send_text(ws, f"ERR:{err_msg}")
        return not disconnected
    finally:
        if not reader_task.done():
            reader_task.cancel()
            await asyncio.gather(reader_task, return_exceptions=True)


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    print("ESP32 connected to /ws")
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                print("ESP32 disconnected")
                return
            if msg.get("text") == "START":
                print("START received")
                keep_alive = await run_one_turn(ws)
                if not keep_alive:
                    print("ESP32 disconnected")
                    return
    except WebSocketDisconnect:
        print("ESP32 disconnected")
    except Exception:
        traceback.print_exc()
