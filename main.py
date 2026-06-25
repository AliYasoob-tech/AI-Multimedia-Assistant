import os
import uuid
from dotenv import load_dotenv

from utils.audio_processor import process_input
from core.transcribe import transcribe_all
from core.summarize import summarize, generate_title
from core.extractor import run_all_extractors
from core.rag_engine import build_rag_chain

load_dotenv()

def run_pipeline(source: str, language: str = "english", context_type: str = "meeting") -> dict:
    print(f"\n🚀 Starting AI {context_type.capitalize()} Assistant...")

    # 1. Process Audio
    chunks = process_input(source)

    # 2. Transcribe
    transcript = transcribe_all(chunks, language)
    print(f"📝 Raw transcription snippet: {transcript[:200]}...\n")

    # 3. Summarize & Title
    print("Generating title and summary...")
    title = generate_title(transcript)
    summary = summarize(transcript)

    # 4. Extractors (Running concurrently based on context_type)
    extractions = run_all_extractors(transcript, context_type)

    # 5. Build RAG (With unique source ID to prevent data bleeding)
    print("Vectorizing transcript for Q&A...")
    source_id = str(uuid.uuid4())
    rag_chain = build_rag_chain(transcript, source_id=source_id, context_type=context_type)

    # Combine all results
    result = {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "rag_chain": rag_chain,
    }
    \
    result.update(extractions)

    return result

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("   WELCOME TO THE AI MULTIMEDIA ASSISTANT")
    print("=" * 60 + "\n")

    # CLI Inputs
    source = input("Enter YouTube URL or local file path: ").strip()
    language = input("Language (english/hinglish) [default: english]: ").strip() or "english"
    context_type = input("Context type (meeting/lecture/podcast/video) [default: meeting]: ").strip().lower() or "meeting"
    
    try:
        result = run_pipeline(source, language, context_type)
        
        # --- Display Results ---
        print("\n" + "=" * 60)
        print(f"📌 Title: {result['title']}")
        print(f"\n📋 Summary:\n{result['summary']}")
        print("-" * 60)

        # Dynamically print extractions based on what the parallel orchestrator returned
        if "action_items" in result:
            print(f"\n✅ Action Items:\n{result['action_items']}")
        if "decisions" in result:
            print(f"\n🔑 Key Decisions:\n{result['decisions']}")
        if "questions" in result:
            print(f"\n❓ Open Questions:\n{result['questions']}")
        if "key_concepts" in result:
            print(f"\n🧠 Key Concepts:\n{result['key_concepts']}")
        if "notable_quotes" in result:
            print(f"\n💬 Notable Quotes:\n{result['notable_quotes']}")
            
        print("=" * 60)

        # --- Phase 2: RAG Chat ---
        print(f"\n💬 Chat with your {context_type} (type 'exit' to quit)\n")
        rag_chain = result["rag_chain"]
        
        while True:
            question = input("You: ").strip()
            if question.lower() in ["exit", "quit", "q"]:
                print("👋 Goodbye!")
                break
            if not question:
                continue
            
            # Using direct invocation since we are managing the UI loop here
            answer = rag_chain.invoke(question)
            print(f"\n🤖 Assistant: {answer}\n")
            
    except Exception as e:
        print(f"\n❌ A fatal error occurred: {e}")