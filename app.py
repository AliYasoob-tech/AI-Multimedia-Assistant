import streamlit as st
import tempfile
import os

from main import run_pipeline 

# --- Page Configuration ---
st.set_page_config(
    page_title="AI Multimedia Assistant",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)


if "result" not in st.session_state:
    st.session_state.result = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Sidebar Controls 
with st.sidebar:
    st.title("⚙️ Setup")
    
    input_type = st.radio("Input Source", ["YouTube URL", "Local File"])
    
    source_path = None
    if input_type == "YouTube URL":
        source_path = st.text_input("Enter YouTube Link:")
    else:
        uploaded_file = st.file_uploader("Upload Audio/Video", type=['mp4', 'mp3', 'wav', 'm4a', 'webm'])
        if uploaded_file is not None:
            temp_dir = tempfile.mkdtemp()
            source_path = os.path.join(temp_dir, uploaded_file.name)
            with open(source_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
    
    st.divider()
    
    context_type = st.selectbox(
        "Content Type", 
        ["meeting", "lecture", "podcast", "video"],
        help="Helps the AI understand the context of the audio."
    )
    language = st.selectbox("Language", ["english", "hinglish"])
    
    process_btn = st.button("🚀 Process Content", use_container_width=True, type="primary")


if process_btn:
    if not source_path:
        st.error("Please provide a valid YouTube URL or upload a file.")
    else:
        st.session_state.chat_history = []
        
        with st.spinner(f"Processing {context_type}... (This may take a few minutes)"):
            try:
                st.session_state.result = run_pipeline(source_path, language, context_type)
                st.success("Processing Complete!")
            except Exception as e:
                st.error(f"An error occurred: {e}")

# --- Main UI ---
if st.session_state.result:
    res = st.session_state.result
    
    # Header
    st.title(res.get("title", "Untitled Content"))
    
    # Define tabs for a clean, organized layout
    tab_overview, tab_insights, tab_chat, tab_transcript = st.tabs([
        "📊 Overview", "💡 Insights", "💬 Chat", "📜 Transcript"
    ])
    
    # 1. OVERVIEW TAB
    with tab_overview:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            if input_type == "YouTube URL" and source_path:
                st.video(source_path)
            elif input_type == "Local File" and source_path and source_path.endswith(('.mp4', '.webm')):
                st.video(source_path)
            elif input_type == "Local File" and source_path:
                st.audio(source_path)
                
        with col2:
            st.subheader("Summary")
            st.info(res.get("summary", "No summary generated."))

    # 2. INSIGHTS TAB
    with tab_insights:
        # Dynamically display the extractions based on what the backend returned
        col1, col2 = st.columns(2)
        
        with col1:
            if "action_items" in res:
                with st.expander("✅ Action Items", expanded=True):
                    st.write(res["action_items"])
            if "key_concepts" in res:
                with st.expander("🧠 Key Concepts", expanded=True):
                    st.write(res["key_concepts"])
                    
        with col2:
            if "decisions" in res:
                with st.expander("🔑 Key Decisions", expanded=True):
                    st.write(res["decisions"])
            if "questions" in res:
                with st.expander("❓ Open Questions", expanded=True):
                    st.write(res["questions"])
            if "notable_quotes" in res:
                with st.expander("💬 Notable Quotes", expanded=True):
                    st.write(res["notable_quotes"])

    # 3. CHAT TAB (RAG INTERFACE)
    with tab_chat:
        st.subheader(f"Ask questions about the {context_type}")
        
        # Display existing chat history
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                
        # Chat input
        if prompt := st.chat_input("Type your question here..."):
            # Append user message to UI
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
                
            # Generate AI response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    # Call the RAG chain stored in our backend result
                    answer = res["rag_chain"].invoke(prompt)
                    st.markdown(answer)
                    
            # Save AI response to history
            st.session_state.chat_history.append({"role": "assistant", "content": answer})

    # 4. TRANSCRIPT TAB
    with tab_transcript:
        st.download_button(
            label="⬇️ Download Transcript",
            data=res.get("transcript", ""),
            file_name="transcript.txt",
            mime="text/plain"
        )
        st.markdown("### Raw Text")
        # Use a container with a fixed height to keep the UI from becoming massively long
        with st.container(height=400):
            st.write(res.get("transcript", "No transcript available."))
else:
    # Landing page state
    st.markdown("""
        <div style='text-align: center; margin-top: 50px;'>
            <h3>Welcome to your AI Multimedia Assistant</h3>
            <p>Upload a file or enter a YouTube URL in the sidebar to get started.</p>
        </div>
    """, unsafe_allow_html=True)