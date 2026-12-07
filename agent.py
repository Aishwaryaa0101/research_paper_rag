import os
import time
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import errors
from sentence_transformers import SentenceTransformer

load_dotenv()
MODEL_NAME = "gemini-2.5-flash"
TOP_K = 3

embedder = SentenceTransformer("all-MiniLM-L6-v2")
collection = chromadb.PersistentClient(path="chroma_db").get_collection("papers")
gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def ask_gemini(prompt, tries=4):
    """Send a prompt to Gemini. If Gemini is busy, wait and try again."""
    for attempt in range(tries):
        try:
            response = gemini.models.generate_content(model=MODEL_NAME, contents=prompt)
            return (response.text or "").strip()
        except errors.APIError as e:
            if e.code in (429, 503) and attempt < tries - 1:
                wait = 10 * (attempt + 1)
                print(f"[Gemini busy ({e.code}), retrying in {wait}s...]")
                time.sleep(wait)
            else:
                raise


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
def rewriter_agent(question, failed_query=None):
    """Turn the user's question into a clear search query."""
    retry_note = ""
    if failed_query:
        retry_note = f"""The previous search query "{failed_query}" found nothing useful.
Write a DIFFERENT query using other words or related terms."""
    prompt = f"""You improve search queries for a research-paper search engine.
Rewrite the user's question into one clear, specific search query.
Keep the original meaning. Fix spelling. Add useful technical keywords if they help.
{retry_note}
Reply with ONLY the rewritten query, nothing else.

Question: {question}"""
    return ask_gemini(prompt)


# ---------- AGENT 3: GRADER ----------
def grader_agent(question, chunks):
    """Return the positions of the chunks that really help answer the question."""
    numbered = "\n\n".join(f"[{i+1}]\n{c}" for i, c in enumerate(chunks))
    prompt = f"""You check whether text chunks are relevant to a question.

Question: {question}

Chunks:
{numbered}

Reply with ONLY the numbers of the relevant chunks, separated by commas (for example: 1,3).
If none are relevant, reply with NONE."""
    reply = ask_gemini(prompt)
    keep = []
    for part in reply.replace(" ", "").split(","):
        if part.isdigit() and 1 <= int(part) <= len(chunks):
            keep.append(int(part) - 1)
    return keep


# ---------- AGENT 4: SELF-CHECKER ----------
def checker_agent(answer, chunks):
    """Check that the answer is backed by the chunks. Returns True or False."""
    context = "\n\n".join(chunks)
    prompt = f"""You are a fact checker.
Is every claim in the ANSWER supported by the CONTEXT?
Reply with exactly one word: YES or NO.

CONTEXT:
{context}

ANSWER:
{answer}"""
    return ask_gemini(prompt).strip().upper().startswith("YES")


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


# ---------- MAIN LOOP (runs only with: python agent.py) ----------
if __name__ == "__main__":
    while True:
        question = input("\nAsk a question (or type exit): ")
        if question.strip().lower() in ("exit", "quit"):
            break

        route = router_agent(question)
        print(f"[Router] decision: {route}")

        if route == "SEARCH":
            # try 1: rewrite, search, grade
            search_query = rewriter_agent(question)
            print(f"[Rewriter] search query: {search_query}")
            chunks, sources = retrieve(search_query)
            keep = grader_agent(question, chunks)
            print(f"[Grader] relevant chunks: {len(keep)} of {len(chunks)}")

            # try 2: if nothing useful, rewrite differently and search again
            if not keep:
                search_query = rewriter_agent(question, failed_query=search_query)
                print(f"[Rewriter] retry query: {search_query}")
                chunks, sources = retrieve(search_query)
                keep = grader_agent(question, chunks)
                print(f"[Grader] relevant chunks: {len(keep)} of {len(chunks)}")

            if keep:
                good_chunks = [chunks[i] for i in keep]
                good_sources = [sources[i] for i in keep]
                answer = answer_from_papers(question, good_chunks, good_sources)
                supported = checker_agent(answer, good_chunks)
                print(f"[Checker] answer backed by papers: {'YES' if supported else 'NO'}")
                print("\nAnswer:\n" + answer)
                if not supported:
                    print("\nNote: parts of this answer may not be fully backed by the papers.")
                print("\nSources used:", ", ".join(sorted(set(good_sources))))
            else:
                print("\nAnswer:\nI couldn't find this in the papers, even after searching twice.")
        else:
            print("\nAnswer:\n" + answer_directly(question))