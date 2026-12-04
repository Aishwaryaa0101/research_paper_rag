import os
import chromadb
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

load_dotenv()  # reads GEMINI_API_KEY from your .env file
MODEL_NAME = "gemini-2.5-flash"
TOP_K = 3

embedder = SentenceTransformer("all-MiniLM-L6-v2")
collection = chromadb.PersistentClient(path="chroma_db").get_collection("papers")
gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

question = input("Ask a question: ")

# 1. Search: find the closest chunks
results = collection.query(
    query_embeddings=embedder.encode([question]).tolist(), n_results=TOP_K
)
chunks = results["documents"][0]
sources = [m["source"] for m in results["metadatas"][0]]

# 2. Prompt: paste the chunks in with the question
context = "\n\n".join(f"[Source: {s}]\n{c}" for s, c in zip(sources, chunks))
prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on these papers."
Mention which source file you used.

Context:
{context}

Question: {question}"""

# 3. Answer: Gemini writes the reply from the chunks
response = gemini.models.generate_content(model=MODEL_NAME, contents=prompt)
print("\nAnswer:\n" + response.text)
print("\nSources used:", ", ".join(sorted(set(sources))))