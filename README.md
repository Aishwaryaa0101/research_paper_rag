# Research Paper RAG

Ask questions about research papers in plain English and get answers grounded in the papers themselves, with the source file named.

I built this to learn how Retrieval-Augmented Generation (RAG) works from the ground up: reading PDFs, chunking, embeddings, a vector database, and an LLM that answers only from what was retrieved.

## How it works

```
Stage 1 - build the library (ingest.py, run once)
  PDFs  ->  chunk (800 chars, 100 overlap)  ->  embed (all-MiniLM-L6-v2)  ->  store in ChromaDB

Stage 2 - answer a question (ask.py, every time)
  question  ->  embed  ->  find top-3 closest chunks  ->  paste into prompt  ->  Gemini writes the answer
```

The prompt tells the model to use **only** the retrieved chunks and to say
*"I don't know based on these papers"* when the answer isn't there. That is what stops it from making things up.

## Example

**Q:** What is Graph RAG-Tool Fusion and how does it improve tool retrieval?

**A:** It combines vector search with a tool knowledge graph: vector search finds the first tools, then graph traversal adds their dependencies. It reaches 85.6% vs 21.0% mAP@10 on ToolLinkOS and 52.1% vs 44.0% on ToolSandbox compared with the best baseline. *(Source: 2502.07223v1.pdf)*

**Q:** Who won the cricket World Cup?

**A:** I don't know based on these papers.

## Tech stack

| Part | Tool |
|---|---|
| PDF reading | pypdf |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`, runs locally) |
| Vector database | ChromaDB (stored on disk) |
| Answer generation | Google Gemini API (`gemini-2.5-flash`) |
| Secrets | python-dotenv (`.env`, never committed) |

## Project structure

```
research-paper-rag/
├── ingest.py          # reads PDFs, chunks, embeds, stores in ChromaDB
├── search.py          # retrieval only: shows the top-3 chunks for a question
├── ask.py             # full RAG: retrieval + Gemini answer with sources
├── requirements.txt
├── .gitignore         # keeps .env, venv/, chroma_db/ and PDFs out of Git
└── docs/              # put your PDFs here (not included in the repo)
```

## Run it yourself

1. Clone the repo and create a virtual environment
   ```
   git clone https://github.com/Aishwaryaa0101/research-paper-rag.git
   cd research-paper-rag
   python -m venv venv
   venv\Scripts\activate          (Windows)
   source venv/bin/activate       (Mac/Linux)
   ```
2. Install the libraries
   ```
   pip install -r requirements.txt
   ```
3. Get a free API key from [Google AI Studio](https://aistudio.google.com) and create a `.env` file:
   ```
   GEMINI_API_KEY=your-key-here
   ```
4. Put a few PDFs in the `docs/` folder, then build the library
   ```
   python ingest.py
   ```
5. Ask questions
   ```
   python ask.py
   ```

## What I learned

- Why documents are chunked, and why chunks overlap
- How embeddings turn text into numbers so search works by meaning, not exact words
- What top-k retrieval is and how distance scores rank results
- How prompt rules keep an LLM grounded in retrieved context
- Keeping API keys out of code and out of Git

## Next steps

- [ ] Distance cut-off: skip the LLM when no chunk is close enough
- [ ] Log questions the system couldn't answer, to see what's missing
- [ ] Automatic ingestion: new PDFs added to `docs/` are indexed on their own
- [ ] Agentic fallback: search the web when the papers don't have the answer
- [ ] Retry or switch model when the API is busy (503 errors)
