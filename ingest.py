import os, glob
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

try:
    from config import GEMINI_KEY
except ImportError:
    GEMINI_KEY = os.environ["GEMINI_API_KEY"]

files = glob.glob("data/*.pdf")
print("PDFs found:", len(files))

docs = []
for f in files:
    pages = PyPDFLoader(f).load()
    for p in pages:
        p.metadata["source"] = os.path.basename(f)
    docs.extend(pages)
    print(os.path.basename(f), len(pages), "pages")

splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
chunks = splitter.split_documents(docs)
print("Chunks:", len(chunks))

emb = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", api_key=GEMINI_KEY)
db = FAISS.from_documents(chunks, emb)
db.save_local("faiss_index")
print("Saved faiss_index")