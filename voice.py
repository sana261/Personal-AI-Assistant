
from groq import Groq
from gtts import gTTS
from io import BytesIO
import os


client = Groq(api_key=os.getenv("GROQ_API_KEY"))


# VOICE TO TEXT
def transcribe_audio(audio_bytes):

    try:

        audio_file = BytesIO(audio_bytes)
        audio_file.name = "recording.wav"

        result = client.audio.transcriptions.create(
            file=audio_file,
            model="whisper-large-v3-turbo",
            response_format="text"
        )

        return str(result)

    except Exception as e:
        return f"Voice transcription error: {e}"


# TEXT TO VOICE
def text_to_speech(text):

    try:

        audio_buffer = BytesIO()

        tts = gTTS(
            text=text,
            lang="en"
        )

        tts.write_to_fp(audio_buffer)

        audio_buffer.seek(0)

        return audio_buffer.read()

    except Exception as e:
        return None

