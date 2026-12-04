import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("papers")

question = input("Ask a question: ")

# turn the question into numbers, then find the 3 closest chunks
q_embedding = model.encode([question]).tolist()
results = collection.query(query_embeddings=q_embedding, n_results=3)

for i in range(3):
    print(f"\n--- Result {i+1} | {results['metadatas'][0][i]['source']} | distance {results['distances'][0][i]:.3f} ---")
    print(results["documents"][0][i][:400])