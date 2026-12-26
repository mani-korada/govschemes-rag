# Government Schemes RAG Chatbot

**Live demo:** https://govschemes-rag-74ifyfdhdcxphbpfihhide.streamlit.app/

A retrieval-augmented generation (RAG) chatbot that answers questions about Indian
government welfare schemes using official government PDF documents.

## What it does

- Reads official scheme documents (PM-KISAN, MoRD, NSP scholarship guidelines)
- Splits them into chunks and embeds them with Gemini embeddings
- Stores vectors in FAISS for fast similarity search
- Answers questions in a Streamlit chat UI, citing the source PDF and page number
- Lets the user enter age, income and occupation to get personalised scheme answers

## Tech stack

- Python, Streamlit
- Google Gemini API (gemini-3.5-flash + gemini-embedding-001)
- LangChain, FAISS (vector search)
- PyPDF (document loading)

## How it works

1. `ingest.py` loads the PDFs, splits them into ~1000 character chunks,
   creates embeddings and saves the FAISS index.
2. `app.py` takes the user's question, embeds it, retrieves the top matching
   chunks from FAISS and sends them to Gemini as context.
3. The model answers only from the retrieved context and shows the sources.

## Setup

1. Install dependencies: `pip install -r requirements.txt`
2. Create a `config.py` file in the project folder with your own Gemini key:
   `GEMINI_KEY = "your_api_key_here"`
3. Put your scheme PDFs in the `data/` folder
4. Run `python ingest.py` once to build the index
5. Run `streamlit run app.py