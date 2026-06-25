import os
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

# Assuming this imports from your newly refactored vector_store.py
from core.vector_store import build_vector_store, load_vector_store, get_retriever

def get_llm():
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise ValueError("MISTRAL_API_KEY environment variable is missing.")
        
    return ChatMistralAI(
        model="mistral-small-latest",
        mistral_api_key=api_key,
        temperature=0.3,
    )

def format_docs(docs) -> str:
    return "\n\n".join([doc.page_content for doc in docs])

def _create_chain(retriever, context_type: str):
    """
    Helper function to keep prompt and chain logic DRY.
    Dynamically injects the context_type (meeting, lecture, podcast) into the prompt.
    """
    llm = get_llm()
    
    # Dynamically format the system string based on the media type
    system_prompt = f"""You are an expert {context_type} assistant. Answer the user's question 
                        based ONLY on the {context_type} context provided below.

                        If the answer is not found in the context, say: 
                        "I could not find this information in the provided context."

                        Always be concise and precise. If quoting someone, mention it clearly.

                        Context from {context_type}:
                        {{context}}"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}"),
    ])

    # Full LCEL RAG pipeline
    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        }
        | prompt 
        | llm 
        | StrOutputParser()
    )
    
    return rag_chain

def build_rag_chain(transcript: str, source_id: str, context_type: str = "meeting"):
    """
    Builds a new vector store from a transcript and returns the RAG chain.
    """
    vector_store = build_vector_store(transcript, source_id, context_type)
    retriever = get_retriever(vector_store, source_id, k=4)
    return _create_chain(retriever, context_type)

def load_rag_chain(source_id: str, context_type: str = "meeting"):
    """
    Loads an existing vector store from disk and returns the RAG chain
    filtered specifically to the requested source_id.
    """
    vector_store = load_vector_store()
    retriever = get_retriever(vector_store, source_id, k=4)
    return _create_chain(retriever, context_type)

def ask_question(rag_chain, question: str) -> str:
    """Executes the chain and prints the flow for debugging."""
    print(f"\nQuestion: {question}")
    answer = rag_chain.invoke(question)
    print(f"Answer: {answer}\n")
    return answer