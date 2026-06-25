import os
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter

def get_llm():
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise ValueError("MISTRAL_API_KEY environment variable is missing.")
        
    return ChatMistralAI(
        model="mistral-small-latest", 
        mistral_api_key=api_key, 
        temperature=0.3
    )

def split_transcript(transcript: str) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200
    )
    return splitter.split_text(transcript)

def summarize(transcript: str) -> str:
    llm = get_llm()

    # Summarize individual chunks
    map_prompt = ChatPromptTemplate.from_messages([
        ("system", "Summarize this portion of a meeting transcript concisely."),
        ("human", "{text}"),
    ])
    
    map_chain = map_prompt | llm | StrOutputParser()
    chunks = split_transcript(transcript)


    print(f"Mapping {len(chunks)} chunks concurrently...")
    chunk_inputs = [{"text": chunk} for chunk in chunks]
    chunk_summaries = map_chain.batch(chunk_inputs)

    combined_text = "\n\n".join(chunk_summaries)

    combined_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert meeting summarizer. Combine these partial summaries "
            "into one final professional meeting summary in bullet points."
        ),
        ("human", "{text}"),
    ])

    combined_chain = combined_prompt | llm | StrOutputParser()
    
    print("Reducing partial summaries into final output...")
    return combined_chain.invoke({"text": combined_text})

def generate_title(transcript: str) -> str:
    llm = get_llm()

    title_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Based on the meeting transcript, generate a short professional meeting title "
            "(max 8 words). Only return the title, nothing else."
        ),
        ("human", "{text}"),
    ])
    
    title_chain = title_prompt | llm | StrOutputParser()
    
    return title_chain.invoke({"text": transcript[:2000]})