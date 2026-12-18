
import streamlit as st
import torch
from transformers import pipeline
from pypdf import PdfReader
import tempfile
import os

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Text Summarization AI",
    page_icon="📄",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101827, #172554);
    color: white;
}

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    color: #60a5fa;
}

.subtitle {
    text-align: center;
    color: #cbd5e1;
    font-size: 17px;
    margin-bottom: 30px;
}

div.stButton > button {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #7c3aed, #2563eb);
    color: white;
}

textarea {
    border-radius: 12px !important;
}

.result-box {
    background: #1e293b;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #475569;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD AI MODEL ----------------

@st.cache_resource
def load_model():
    return pipeline(
        "summarization",
        model="sshleifer/distilbart-cnn-12-6",
        device=-1
    )

# ---------------- TEXT EXTRACTION ----------------

def extract_pdf_text(uploaded_file):
    reader = PdfReader(uploaded_file)
    pages = []

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            pages.append(page_text)

    return "\n".join(pages)

# ---------------- SUMMARIZATION ----------------

def summarize_text(text, summary_length):
    summarizer = load_model()

    # Split long text into smaller chunks
    words = text.split()
    chunk_size = 700
    chunks = [
        " ".join(words[i:i + chunk_size])
        for i in range(0, len(words), chunk_size)
    ]

    summaries = []

    for chunk in chunks:
        if len(chunk.split()) < 30:
            summaries.append(chunk)
            continue

        result = summarizer(
            chunk,
            max_length=summary_length,
            min_length=max(15, summary_length // 3),
            do_sample=False,
            truncation=True
        )

        summaries.append(result[0]["summary_text"])

    return " ".join(summaries)

# ---------------- APPLICATION UI ----------------

st.markdown(
    '<div class="main-title">Text Summarization AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Convert lengthy text into clear and concise summaries using AI.</div>',
    unsafe_allow_html=True
)

st.divider()

# Input selection
input_method = st.radio(
    "Choose your input method",
    ["Enter Text", "Upload PDF"],
    horizontal=True
)

input_text = ""

if input_method == "Enter Text":

    input_text = st.text_area(
        "Enter or paste your text here",
        height=250,
        placeholder="Paste your article, notes, or paragraphs here..."
    )

else:

    uploaded_pdf = st.file_uploader(
        "Upload your PDF file",
        type=["pdf"]
    )

    if uploaded_pdf:
        try:
            input_text = extract_pdf_text(uploaded_pdf)

            if input_text.strip():
                st.success("PDF text extracted successfully!")
                st.info(f"Extracted approximately {len(input_text.split())} words.")
            else:
                st.warning("No selectable text found in this PDF.")

        except Exception as e:
            st.error(f"Unable to read PDF: {e}")

# Summary settings
st.divider()

col1, col2 = st.columns(2)

with col1:
    summary_length = st.select_slider(
        "Summary length",
        options=[50, 75, 100, 125, 150],
        value=100
    )

with col2:
    st.metric("Input word count", len(input_text.split()))

# Generate button
if st.button("Generate AI Summary"):

    if not input_text.strip():
        st.warning("Please enter text or upload a PDF first.")

    elif len(input_text.split()) < 30:
        st.warning("Please provide at least 30 words for summarization.")

    else:
        try:
            with st.spinner("AI is analyzing your content and generating a summary..."):

                summary = summarize_text(
                    input_text,
                    summary_length
                )

                st.session_state["summary"] = summary

            st.success("Summary generated successfully!")

        except Exception as e:
            st.error(f"An error occurred: {e}")

# Display result
if "summary" in st.session_state:

    st.divider()

    st.subheader("Your AI Generated Summary")

    st.markdown(
        f'<div class="result-box">{st.session_state["summary"]}</div>',
        unsafe_allow_html=True
    )

    st.download_button(
        label="Download Summary",
        data=st.session_state["summary"],
        file_name="AI_Summary.txt",
        mime="text/plain"
    )

    st.metric(
        "Summary word count",
        len(st.session_state["summary"].split())
    )

st.divider()

st.caption("Powered by Python • Streamlit • Hugging Face Transformers")
