import os
import requests
import whisper
import io
from pydub import AudioSegment

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
SARVAM_STT_TRANSLATE_URL = "https://api.sarvam.ai/speech-to-text-translate"
SARVAM_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v2.5")
SARVAM_PIECE_SECONDS = 25

_model = None


def load_model():
    global _model
    if _model is None:
        print("\nLoading Whisper model...")
        _model = whisper.load_model(WHISPER_MODEL)
        print("Whisper model loaded successfully.\n")
    return _model


def transcribe_chunk_whisper(chunk_path: str) -> str:
    """Transcribe audio using the local Whisper model."""
    model = load_model()
    result = model.transcribe(chunk_path, task="transcribe")
    return result["text"]


def _send_to_sarvam(piece: AudioSegment, index: int) -> str:
    """Send an in-memory audio piece to Sarvam and return the transcript."""
    headers = {"api-subscription-key": SARVAM_API_KEY}

    # Export directly to memory buffer instead of writing to disk
    buffer = io.BytesIO()
    piece.export(buffer, format="wav")
    buffer.seek(0) # Reset buffer pointer to the beginning

    # Name the file virtually for the API
    virtual_filename = f"piece_{index}.wav"
    files = {"file": (virtual_filename, buffer, "audio/wav")}
    data = {"model": SARVAM_MODEL, "with_diarization": "false"}
    
    response = requests.post(
        SARVAM_STT_TRANSLATE_URL,
        headers=headers,
        files=files,
        data=data,
        timeout=120,
    )

    if not response.ok:
        print(f"\nSarvam returned {response.status_code}")
        print(f"Response body: {response.text}\n")
        response.raise_for_status()

    return response.json().get("transcript", "")


def transcribe_chunk_sarvam(chunk_path: str) -> str:
    """
    Splits chunk into 25-second pieces and sends them to Sarvam.
    """
    if not SARVAM_API_KEY:
        raise RuntimeError("SARVAM_API_KEY is not set in environment / .env")

    audio = AudioSegment.from_wav(chunk_path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000

    full_text = []
    total_pieces = (len(audio) + piece_ms - 1) // piece_ms

    for i, start in enumerate(range(0, len(audio), piece_ms)):
        piece = audio[start: start + piece_ms]
        print(f"  → Sarvam piece {i + 1}/{total_pieces} ...")
        
        # Pass the pydub audio object directly
        text = _send_to_sarvam(piece, i)
        full_text.append(text)

    # Join with spaces for a clean transcript
    return " ".join(full_text).strip()


def transcribe_chunk(chunk_path: str, language: str = "english") -> str:
    """
    Route one chunk to Whisper or Sarvam depending on language choice.
    - english  → Whisper (local model)
    - hinglish → Sarvam (translates to English while transcribing)
    """
    if language.lower() == "hinglish":
        return transcribe_chunk_sarvam(chunk_path)
    return transcribe_chunk_whisper(chunk_path)


def transcribe_all(chunks: list, language: str = "english") -> str:
    """Transcribes a list of audio chunk paths and combines the results."""
    full_transcript = []
    engine = "Sarvam AI" if language.lower() == "hinglish" else "Whisper"
    
    print(f"Using {engine} for transcription.")

    for i, chunk in enumerate(chunks):
        print(f"Transcribing chunk {i+1}/{len(chunks)}")
        text = transcribe_chunk(chunk_path=chunk, language=language)
        full_transcript.append(text)
    
    print("\nTranscription Completed")
    return " ".join(full_transcript)