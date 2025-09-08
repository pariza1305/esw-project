import os
import easyocr
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# -----------------------------
# CONFIG
# -----------------------------
IMAGE_PATH = "osn.png"  # path to your single image
CHUNK_SIZE = 500          # number of words per chunk
TOP_K = 3                 # number of relevant chunks to retrieve per query

# -----------------------------
# STEP 1: Extract text from image
# -----------------------------
reader = easyocr.Reader(['en'])
result = reader.readtext(IMAGE_PATH, detail=0)  # detail=0 returns only text
text = " ".join(result)
print("Extracted text:\n", text)

# -----------------------------
# STEP 2: Split text into chunks
# -----------------------------
def split_text(text, chunk_size=CHUNK_SIZE):
    words = text.split()
    chunks = [' '.join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]
    return chunks

chunks = split_text(text)

# -----------------------------
# STEP 3: Generate embeddings
# -----------------------------
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
embeddings = model.encode(chunks)

# -----------------------------
# STEP 4: Build FAISS index
# -----------------------------
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings.astype('float32'))

# -----------------------------
# STEP 5: Query function
# -----------------------------
def query_index(query, index, model, chunks, top_k=TOP_K):
    query_vec = model.encode([query]).astype('float32')
    D, I = index.search(query_vec, top_k)
    relevant_chunks = [chunks[i] for i in I[0]]
    return " ".join(relevant_chunks)

# -----------------------------
# STEP 6: Example query loop
# -----------------------------
while True:
    query = input("\nEnter your question (or 'exit' to quit): ")
    if query.lower() == 'exit':
        break
    answer = query_index(query, index, model, chunks)
    print("\nAnswer context:\n", answer)
