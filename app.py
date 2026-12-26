import os
import tempfile

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from config import GEMINI_KEY
except ImportError:
    GEMINI_KEY = st.secrets["GEMINI_API_KEY"]

st.set_page_config(page_title="Government Schemes Assistant", page_icon="IN", layout="centered")

st.markdown("""
<style>
.block-container { padding-top: 1.5rem; max-width: 860px; }
h1 { font-size: 2rem; margin-bottom: 0rem; }
.sub { color: #6b7280; font-size: 0.9rem; margin-bottom: 1.2rem; }
.stButton>button { border-radius: 10px; padding: 0.45rem 1.1rem; }
[data-testid="stSidebar"] { background-color: #f6f7fb; }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1>Government Schemes Assistant</h1>", unsafe_allow_html=True)
st.markdown('<div class="sub">PM-KISAN | Ayushman Bharat | National Scholarship Portal</div>', unsafe_allow_html=True)

@st.cache_resource
def load_db():
    emb = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", api_key=GEMINI_KEY)
    return FAISS.load_local("faiss_index", emb, allow_dangerous_deserialization=True)

db = load_db()
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", api_key=GEMINI_KEY, temperature=0.2)

if "history" not in st.session_state:
    st.session_state.history = []
if "docs_added" not in st.session_state:
    st.session_state.docs_added = []

with st.sidebar:
    st.markdown("### Eligibility check")
    age = st.number_input("Age", min_value=1, max_value=100, value=21)
    income = st.number_input("Annual family income (Rs)", min_value=0, max_value=5000000, value=100000, step=10000)
    occupation = st.selectbox("Occupation", ["Student", "Farmer", "Private employee", "Government employee", "Self employed", "Unemployed", "Other"])
    state = st.selectbox("State", ["Andhra Pradesh", "Telangana", "Tamil Nadu", "Karnataka", "Kerala", "Maharashtra", "Odisha", "Other"])
    include_details = st.checkbox("Include my details in the question", value=False)

    st.divider()
    st.markdown("### Add a document")
    uploaded = st.file_uploader("Upload a scheme PDF", type=["pdf"])
    if uploaded is not None and st.button("Add to knowledge base"):
        with st.spinner("Reading and indexing..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded.read())
                tmp_path = tmp.name
            pages = PyPDFLoader(tmp_path).load()
            for page in pages:
                page.metadata["source"] = uploaded.name
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
            chunks = splitter.split_documents(pages)
            db.add_documents(chunks)
            os.unlink(tmp_path)
        st.session_state.docs_added.append(f"{uploaded.name} ({len(chunks)} chunks)")
        st.success("Added: " + uploaded.name)

    if st.session_state.docs_added:
        st.caption("Added in this session: " + ", ".join(st.session_state.docs_added))

    st.divider()
    if st.button("Clear chat"):
        st.session_state.history = []
        st.rerun()

    st.caption("Answers come only from the loaded scheme documents, with citations.")

for message in st.session_state.history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.write(source)

question = st.text_input("Your question / Mee prashna", key="question_box")

if st.button("Ask") and question.strip():
    if include_details:
        full_question = (
            f"{question}\n\nMy details: age {age}, annual family income Rs {income}, "
            f"occupation {occupation}, state {state}."
        )
    else:
        full_question = question

    with st.spinner("Searching the scheme documents..."):
        docs = db.similarity_search(full_question, k=4)
        context = "\n\n".join(
            f"[{d.metadata.get('source', 'document')} page {int(d.metadata.get('page', 0)) + 1}]\n{d.page_content}"
            for d in docs
        )
        prompt = (
            "You are an assistant for Indian government welfare schemes. "
            "Answer ONLY from the context below. If the answer is not in the context, "
            "say that the provided documents do not contain that information.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION: {full_question}\n\n"
            "ANSWER:"
        )
        answer = llm.invoke(prompt).content
        sources = sorted({
            f"{d.metadata.get('source', 'document')} - page {int(d.metadata.get('page', 0)) + 1}"
            for d in docs
        })

    st.session_state.history.append({"role": "user", "content": question, "sources": []})
    st.session_state.history.append({"role": "assistant", "content": answer, "sources": sources})
    st.rerun()
