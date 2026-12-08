import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question


# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Video Assistant",
    page_icon="🎬",
    layout="wide",
)

# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
if "result" not in st.session_state:
    st.session_state.result = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of (question, answer)
if "processing" not in st.session_state:
    st.session_state.processing = False


# --------------------------------------------------------------------------
# Core pipeline (mirrors your CLI script, adapted for Streamlit callbacks)
# --------------------------------------------------------------------------
def run_pipeline(source: str, language: str, status) -> dict:
    status.write(" Processing source into audio chunks...")
    chunks = process_input(source)

    status.write(" Transcribing...")
    transcript = transcribe_all(chunks, language)

    status.write(" Generating title...")
    title = generate_title(transcript)

    status.write(" Summarizing...")
    summary = summarize(transcript)

    status.write(" Extracting action items...")
    action_items = extract_action_items(transcript)

    status.write(" Extracting key decisions...")
    decisions = extract_key_decisions(transcript)

    status.write(" Extracting open questions...")
    questions = extract_questions(transcript)

    status.write(" Building chat index...")
    rag_chain = build_rag_chain(transcript)

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
    }


# --------------------------------------------------------------------------
# Sidebar — input controls
# --------------------------------------------------------------------------
with st.sidebar:
    st.title("AI Video Assistant")
    st.caption("Turn any meeting or video into a searchable, summarized transcript.")

    st.markdown("### Source")
    input_mode = st.radio("Choose input type", ["YouTube URL", "Upload file"], label_visibility="collapsed")

    source = None
    tmp_path = None

    if input_mode == "YouTube URL":
        source = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
    else:
        uploaded_file = st.file_uploader(
            "Upload audio/video file",
            type=["mp4", "mp3", "wav", "m4a", "mov", "mkv"],
        )
        if uploaded_file is not None:
            suffix = os.path.splitext(uploaded_file.name)[1]
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tmp.write(uploaded_file.read())
            tmp.close()
            tmp_path = tmp.name
            source = tmp_path
            st.success(f"Uploaded: {uploaded_file.name}")

    st.markdown("### Language")
    language = st.selectbox("Language", ["english", "hinglish"], label_visibility="collapsed")

    run_clicked = st.button("🚀 Run Analysis", type="primary", use_container_width=True, disabled=st.session_state.processing)

    if st.session_state.result is not None:
        if st.button("🗑️ Clear results", use_container_width=True):
            st.session_state.result = None
            st.session_state.chat_history = []
            st.rerun()


# --------------------------------------------------------------------------
# Trigger pipeline
# --------------------------------------------------------------------------
if run_clicked:
    if not source:
        st.sidebar.error("Please provide a YouTube URL or upload a file first.")
    else:
        st.session_state.processing = True
        st.session_state.chat_history = []
        with st.status("Running AI Video Assistant pipeline...", expanded=True) as status:
            try:
                result = run_pipeline(source, language, status)
                st.session_state.result = result
                status.update(label="Done!", state="complete", expanded=False)
            except Exception as e:
                status.update(label="Pipeline failed", state="error")
                st.sidebar.error(f"Error: {e}")
            finally:
                st.session_state.processing = False
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
        st.rerun()


# --------------------------------------------------------------------------
# Main area
# --------------------------------------------------------------------------
result = st.session_state.result

if result is None:
    st.info(" Add a YouTube URL or upload a file in the sidebar, then click **Run Analysis** to get started.")
    st.stop()

st.header(f" {result['title']}")

tab_summary, tab_actions, tab_decisions, tab_questions, tab_transcript, tab_chat = st.tabs(
    ["Summary", " Action Items", " Key Decisions", " Open Questions", " Transcript", " Chat"]
)

with tab_summary:
    st.markdown(result["summary"])

with tab_actions:
    st.markdown(result["action_items"])

with tab_decisions:
    st.markdown(result["key_decisions"])

with tab_questions:
    st.markdown(result["open_questions"])

with tab_transcript:
    st.text_area("Full transcript", result["transcript"], height=500)
    st.download_button(
        " Download transcript (.txt)",
        result["transcript"],
        file_name="transcript.txt",
    )

with tab_chat:
    st.caption("Ask questions about the video/meeting — answered using the transcript via RAG.")

    for q, a in st.session_state.chat_history:
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            st.markdown(a)

    question = st.chat_input("Ask something about this meeting...")
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = ask_question(result["rag_chain"], question)
                st.markdown(answer)
        st.session_state.chat_history.append((question, answer))