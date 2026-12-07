import os
import chromadb
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

load_dotenv()
MODEL_NAME = "gemini-2.5-flash"
TOP_K = 3

embedder = SentenceTransformer("all-MiniLM-L6-v2")
collection = chromadb.PersistentClient(path="chroma_db").get_collection("papers")
gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def ask_gemini(prompt):
    """Send a prompt to Gemini and return its reply as text."""
    response = gemini.models.generate_content(model=MODEL_NAME, contents=prompt)
    return response.text.strip()


# ---------- AGENT 1: ROUTER ----------
def router_agent(question):
    """Decide whether the question needs the papers or not."""
    prompt = f"""You are the router for a research-paper assistant.
Decide how to handle the user's message. Reply with exactly one word:
SEARCH - if it asks about research topics, methods, results, or anything the research papers could answer
DIRECT - if it is a greeting, small talk, or a question about the assistant itself

Message: {question}"""
    decision = ask_gemini(prompt).upper()
    return "DIRECT" if "DIRECT" in decision else "SEARCH"

# ---------- AGENT 2: QUERY REWRITER ----------
def rewriter_agent(question):
    """Turn the user's question into a clear search query."""
    prompt = f"""You improve search queries for a research-paper search engine.
Rewrite the user's question into one clear, specific search query.
Keep the original meaning. Fix spelling. Add useful technical keywords if they help.
Reply with ONLY the rewritten query, nothing else.

Question: {question}"""
    return ask_gemini(prompt)

# ---------- TOOL: search the papers ----------
def retrieve(question):
    results = collection.query(
        query_embeddings=embedder.encode([question]).tolist(), n_results=TOP_K
    )
    chunks = results["documents"][0]
    sources = [m["source"] for m in results["metadatas"][0]]
    return chunks, sources


# ---------- ANSWER from the papers (same as ask.py) ----------
def answer_from_papers(question, chunks, sources):
    context = "\n\n".join(f"[Source: {s}]\n{c}" for s, c in zip(sources, chunks))
    prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on these papers."
Mention which source file you used.

Context:
{context}

Question: {question}"""
    return ask_gemini(prompt)


# ---------- ANSWER directly (no search) ----------
def answer_directly(question):
    prompt = f"""You are a friendly assistant for a research-paper Q&A tool.
Reply briefly to the user's message. If they seem to want research information,
invite them to ask a question about the papers.

Message: {question}"""
    return ask_gemini(prompt)


# ---------- MAIN LOOP ----------
while True:
    question = input("\nAsk a question (or type exit): ")
    if question.strip().lower() in ("exit", "quit"):
        break

    route = router_agent(question)
    print(f"[Router] decision: {route}")

    if route == "SEARCH":
        search_query = rewriter_agent(question)
        print(f"[Rewriter] search query: {search_query}")
        chunks, sources = retrieve(search_query)
        
        print("\nAnswer:\n" + answer_from_papers(question, chunks, sources))
        print("\nSources used:", ", ".join(sorted(set(sources))))
    else:
        print("\nAnswer:\n" + answer_directly(question))