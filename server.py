import asyncio
import io
import os
import traceback
import wave
import edge_tts
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from google import genai
from google.genai import types

app = FastAPI()

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

# Tries first model; automatically falls back to the second on 503/quota errors
MODELS = ["gemini-2.5-flash", "gemini-3.8-flash"]
OUT_CHUNK_BYTES = 2048  # Even-aligned, ESP32 WebSockets-safe chunk size
MAX_AUDIO_BYTES = 1024 * 1024  # ~32 seconds at 16 kHz 16-bit mono

TELUGU_VOICE = "te-IN-ShrutiNeural"
ENGLISH_VOICE = "en-IN-NeerjaNeural"


@app.get("/")
async def home():
    return {"status": "Bujji Flash WebSocket server is running!"}


async def safe_send_text(ws: WebSocket, msg: str):
    try:
        await ws.send_text(msg)
    except Exception:
        pass


def pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def ask_gemini_sync(wav_bytes: bytes) -> str:
    audio_part = types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav")
    prompt = (
        "You are Bujji, a fast pocket voice assistant. "
        "Listen to the user's speech and reply in the SAME language they spoke "
        "(Telugu or English) in ONE short, natural sentence under 15 words. "
        "Do not use markdown, emojis, or special symbols."
    )
    last_err = None
    for model_name in MODELS:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=[prompt, audio_part],
                config=types.GenerateContentConfig(
                    max_output_tokens=300,
                    temperature=0.5,
                ),
            )
            text = (resp.text or "").strip()
            if text:
                print(f"Gemini ({model_name}) replied: {text}")
                return text
        except Exception as e:
            print(f"Model {model_name} failed: {e}")
            last_err = e
    raise last_err if last_err else RuntimeError("Empty Gemini reply")


def pick_voice(text: str) -> str:
    # Use Telugu voice if the reply contains Telugu Unicode characters
    if any("\u0c00" <= ch <= "\u0c7f" for ch in text):
        return TELUGU_VOICE
    return ENGLISH_VOICE


async def text_to_pcm_24k(text: str) -> bytes:
    voice = pick_voice(text)
    communicate = edge_tts.Communicate(text, voice, rate="+10%")
    mp3_data = bytearray()
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio" and chunk.get("data"):
            mp3_data.extend(chunk["data"])
    if not mp3_data:
        raise RuntimeError("edge-tts returned no audio")

    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-i", "pipe:0",
        "-f", "s16le",
        "-acodec", "pcm_s16le",
        "-ar", "24000",
        "-ac", "1",
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    pcm_bytes, stderr = await proc.communicate(input=bytes(mp3_data))
    if proc.returncode != 0:
        err = stderr.decode(errors="ignore").strip()[:100]
        raise RuntimeError(f"ffmpeg failed: {err}")
    return pcm_bytes


async def run_one_turn(ws: WebSocket) -> bool:
    """Collect PCM until END, run Flash + edge-tts, stream 24 kHz PCM back."""
    pcm_in = bytearray()
    while True:
        msg = await ws.receive()
        if msg["type"] == "websocket.disconnect":
            return False
        data = msg.get("bytes")
        text = msg.get("text")
        if data:
            if len(pcm_in) + len(data) <= MAX_AUDIO_BYTES:
                pcm_in.extend(data)
        elif text == "CANCEL":
            print(f"CANCEL received ({len(pcm_in)} bytes)")
            return True
        elif text == "END":
            print(f"END received ({len(pcm_in)} bytes)")
            break

    if not pcm_in:
        await safe_send_text(ws, "ERR:No mic audio")
        return True

    try:
        wav_bytes = pcm_to_wav(bytes(pcm_in), sample_rate=16000)
        reply_text = await asyncio.to_thread(ask_gemini_sync, wav_bytes)
        pcm_out = await text_to_pcm_24k(reply_text)

        # Keep 16-bit PCM sample alignment (even byte count)
        even_len = len(pcm_out) - (len(pcm_out) % 2)
        for i in range(0, even_len, OUT_CHUNK_BYTES):
            await ws.send_bytes(pcm_out[i:i + OUT_CHUNK_BYTES])
            await asyncio.sleep(0.012)  # Smooth pacing for ESP32

        print(f"Reply DONE: sent {even_len} bytes")
        await safe_send_text(ws, "DONE")
        return True
    except WebSocketDisconnect:
        return False
    except FileNotFoundError:
        print("TURN ERROR: ffmpeg not installed in container")
        await safe_send_text(ws, "ERR:ffmpeg missing")
        return True
    except Exception as e:
        err_msg = f"{type(e).__name__}: {str(e)}"[:120]
        print("TURN ERROR:", err_msg)
        traceback.print_exc()
        await safe_send_text(ws, f"ERR:{err_msg}")
        return True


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
