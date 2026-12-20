import asyncio
import io
import os
from flask import Flask, request, Response
from google import genai
from google.genai import types
import edge_tts
from pydub import AudioSegment

app = Flask(__name__)

gemini_client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

VOICE_TELUGU  = "te-IN-ShrutiNeural" # or "te-IN-MohanNeural" (Male)
VOICE_ENGLISH = "en-IN-NeerjaNeural" # or "en-IN-PrabhatNeural" (Male)

async def text_to_pcm(text: str, voice: str) -> bytes:
    communicate = edge_tts.Communicate(text, voice)
    mp3_bytes = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3_bytes.write(chunk["data"])
    mp3_bytes.seek(0)

    audio = AudioSegment.from_mp3(mp3_bytes)
    audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
    return audio.raw_data

@app.route("/", methods=["GET"])
def health():
    return "Telugu & English Pocket AI is live!", 200

@app.route("/ask", methods=["POST"])
def ask():
    audio_data = request.data
    if not audio_data:
        return "No audio received", 400

    prompt = (
        "You are a friendly pocket AI assistant who speaks both Telugu and English. "
        "Listen to the user's audio and reply in the SAME language they spoke "
        "(if they speak Telugu or Tenglish, reply in natural Telugu script; "
        "if they speak English, reply in English). "
        "Keep your answer short (1 to 2 sentences max) with no markdown or symbols. "
        "Start your response with [TE] if replying in Telugu, or [EN] if replying in English."
    )

    ai_response = gemini_client.models.generate_content(
        model="gemini-3.8-flash",
        contents=[
            prompt,
            types.Part.from_bytes(data=audio_data, mime_type="audio/wav")
        ]
    )

    reply_text = (ai_response.text or "").strip()

    # Automatically pick the matching voice
    if reply_text.startswith("[EN]"):
        voice = VOICE_ENGLISH
        reply_text = reply_text.replace("[EN]", "", 1).strip()
    else:
        voice = VOICE_TELUGU
        reply_text = reply_text.replace("[TE]", "", 1).strip()

    pcm_audio = asyncio.run(text_to_pcm(reply_text, voice))
    return Response(pcm_audio, mimetype="application/octet-stream")
