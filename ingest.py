import os
from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer

DOCS_FOLDER = "docs"
CHUNK_SIZE = 800   # characters in each chunk
OVERLAP = 100      # characters shared by neighbouring chunks


# 1. Read: pull all the text out of one PDF
def read_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"
    return text


# 2. Chunk: cut the text into small overlapping pieces
def chunk_text(text):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + CHUNK_SIZE])
        start += CHUNK_SIZE - OVERLAP
    return chunks


# 3. Embed: this model turns text into numbers that capture meaning
model = SentenceTransformer("all-MiniLM-L6-v2")

# 4. Store: ChromaDB saves everything in a folder called chroma_db
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection("papers")

for filename in os.listdir(DOCS_FOLDER):
    if not filename.endswith(".pdf"):
        continue
    text = read_pdf(os.path.join(DOCS_FOLDER, filename))
    chunks = chunk_text(text)
    embeddings = model.encode(chunks).tolist()
    collection.upsert(
        ids=[f"{filename}-{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings,
        metadatas=[{"source": filename, "chunk": i} for i in range(len(chunks))],
    )
    print(f"{filename}: {len(chunks)} chunks stored")

print("Total chunks in library:", collection.count())