import os
import concurrent.futures
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

def get_llm():
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise ValueError("MISTRAL_API_KEY environment variable is missing.")
        
    return ChatMistralAI(
        model="mistral-small-latest", 
        mistral_api_key=api_key, 
        temperature=0.2 # Low temperature is perfect for factual extraction
    )

def build_chain(system_prompt: str):
    """Builds a simplified prompt-to-output chain."""
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{text}"),
    ])
    return prompt | llm | StrOutputParser()

# ---------------------------------------------------------
# Core Extractors
# ---------------------------------------------------------

def extract_action_items(transcript: str, context_type: str = "meeting") -> str:
    chain = build_chain(
        f"You are an expert {context_type} analyst. From the provided transcript, "
        "extract all action items. For each provide:\n"
        "- Task description\n"
        "- Owner (who is responsible)\n"
        "- Deadline (if mentioned, else write 'Not specified')\n\n"
        "Format as a numbered list. If none are found, say 'No action items found.'"
    )
    return chain.invoke({"text": transcript})

def extract_key_decisions(transcript: str, context_type: str = "meeting") -> str:
    chain = build_chain(
        f"You are an expert {context_type} analyst. From the transcript, "
        "extract all key decisions made or final conclusions reached. "
        "Format as a numbered list. If none are found, say 'No key decisions found.'"
    )
    return chain.invoke({"text": transcript})

def extract_questions(transcript: str, context_type: str = "meeting") -> str:
    chain = build_chain(
        f"From the {context_type} transcript, extract all unresolved questions, "
        "audience questions, or topics explicitly mentioned as needing follow-up. "
        "Format as a numbered list. If none are found, say 'No open questions found.'"
    )
    return chain.invoke({"text": transcript})

# ---------------------------------------------------------
# Expanded Extractors (For Lectures, Podcasts, etc.)
# ---------------------------------------------------------

def extract_key_concepts(transcript: str, context_type: str = "lecture") -> str:
    """Ideal for educational videos, lectures, and tutorials."""
    chain = build_chain(
        f"You are an expert educator analyzing a {context_type}. "
        "Extract the core concepts, theories, or definitions discussed. "
        "Format as a bulleted list with the Concept in bold, followed by a brief definition. "
        "If none are found, say 'No specific concepts defined.'"
    )
    return chain.invoke({"text": transcript})

def extract_quotes(transcript: str, context_type: str = "video") -> str:
    """Ideal for interviews, podcasts, or impactful presentations."""
    chain = build_chain(
        f"Analyze this {context_type} transcript and extract 2 to 4 of the most "
        "impactful, insightful, or memorable exact quotes. "
        "Format each quote in quotation marks. If none are noteworthy, say 'No notable quotes found.'"
    )
    return chain.invoke({"text": transcript})

# ---------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------

def run_all_extractors(transcript: str, context_type: str) -> dict:
    """
    Runs relevant extractors concurrently to save massive amounts of time.
    Returns a dictionary of the results.
    """
    print(f"Running extractors concurrently for context: {context_type}...")
    
    # Define which extractors to run based on the context type
    tasks = {
        "action_items": extract_action_items,
        "decisions": extract_key_decisions,
        "questions": extract_questions,
    }
    
    if context_type in ["lecture", "educational video"]:
        tasks["key_concepts"] = extract_key_concepts
    if context_type in ["podcast", "interview"]:
        tasks["notable_quotes"] = extract_quotes

    results = {}
    
    # Execute API calls in parallel
    with concurrent.futures.ThreadPoolExecutor() as executor:
        # Submit tasks
        future_to_key = {
            executor.submit(func, transcript, context_type): key 
            for key, func in tasks.items()
        }
        
        # Collect results as they finish
        for future in concurrent.futures.as_completed(future_to_key):
            key = future_to_key[future]
            try:
                results[key] = future.result()
            except Exception as exc:
                print(f"{key} extraction generated an exception: {exc}")
                results[key] = "Error during extraction."
                
    return results