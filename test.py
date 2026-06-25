from utils.audio_processor import process_input
from core.transcribe import transcribe_all

# source = "https://www.youtube.com/watch?v=wjZofJX0v4M"
source = "https://www.youtube.com/watch?v=LkSwZilRyPI"
language = "hinglish"

chunks = process_input(source=source)

print(transcribe_all(chunks, language))