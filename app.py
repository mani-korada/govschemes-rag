import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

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
st.markdown("<div class='sub'>PM-KISAN | Ayushman Bharat | National Scholarship Portal</div>", unsafe_allow_html=True)

@st.cache_resource
def load_db():
    emb = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", api_key=GEMINI_KEY)
    return FAISS.load_local("faiss_index", emb, allow_dangerous_deserialization=True)

db = load_db()

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.subheader("Eligibility check")
    age = st.number_input("Age", min_value=1, max_value=100, value=21)
    income = st.number_input("Annual family income (Rs)", min_value=0, max_value=5000000, value=100000, step=10000)
    occupation = st.selectbox("Occupation", ["Farmer", "Student", "Salaried", "Self-employed", "Unemployed", "Other"])
    state = st.text_input("State", "Telangana")
    use_profile = st.checkbox("Include my details in the question", value=False)
    st.divider()
    st.caption("Answers come only from the loaded scheme documents, with citations.")

with st.form("ask_form"):
    q = st.text_input("Your question / Mee prashna", placeholder="e.g. What is the eligibility for PM-KISAN?")
    asked = st.form_submit_button("Ask")

if asked and q:
    docs = db.similarity_search(q, k=4)
    context = ""
    for i, d in enumerate(docs):
        context += "[" + str(i + 1) + "] " + d.page_content + "\n\n"

    profile = ""
    if use_profile:
        profile = "User profile: age " + str(age) + ", annual family income Rs " + str(income) + ", occupation " + occupation + ", state " + state + ".\n"

    history_text = ""
    for turn in st.session_state.history[-3:]:
        history_text += "Q: " + turn[0] + "\nA: " + turn[1][:300] + "\n"

    telugu = any(0x0C00 <= ord(ch) <= 0x0C7F for ch in q)
    lang = "Telugu" if telugu else "English"

    prompt = "You are an assistant for Indian government schemes. Answer ONLY from the context. If the answer is not in the context, say you do not know. Answer in " + lang + ". Cite sources like [1], [2].\n\n" + profile + "Previous conversation:\n" + history_text + "\nContext:\n" + context + "\nQuestion: " + q

    models = ["gemini-3.5-flash", "gemini-3.8-flash", "gemini-2.5-flash"]
    answer = None
    last_err = None
    for m in models:
        try:
            llm = ChatGoogleGenerativeAI(model=m, api_key=GEMINI_KEY, temperature=0.2)
            resp = llm.invoke(prompt)
            try:
                answer = resp.text
            except Exception:
                answer = resp.content
            if not isinstance(answer, str):
                answer = str(answer)
            break
        except Exception as e:
            last_err = e

    if answer is None:
        st.error("Model error: " + str(last_err))
    else:
        sources = []
        for i, d in enumerate(docs):
            sources.append(str(i + 1) + ". " + str(d.metadata.get("source", "")) + " (page " + str(d.metadata.get("page", "?")) + ")")
        st.session_state.history.append((q, answer, sources))

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn[0])
    with st.chat_message("assistant"):
        st.write(turn[1])
        with st.expander("Sources"):
            for s in turn[2]:
                st.write(s)

if st.session_state.history:
    if st.button("Clear chat"):
        st.session_state.history = []
        st.rerun()