import subprocess
from PyPDF2 import PdfReader
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# --------- CONFIG ---------
PDF_FILE = "Tutorial_4.pdf"   # Change to your PDF path
CHUNK_SIZE = 2000             # Max characters per chunk
TOP_K = 3                     # Number of chunks to retrieve per query
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Hugging Face model
MODEL_NAME = "llama3.1"       # Ollama model
# --------------------------

# Initialize Hugging Face embedding model
hf_model = SentenceTransformer(EMBEDDING_MODEL)

# --------- PDF Extraction ---------
def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def chunk_text(text, max_chars=2000):
    return [text[i:i+max_chars] for i in range(0, len(text), max_chars)]

# --------- Embeddings ---------
def embed_text(text):
    embedding = hf_model.encode(text)
    return np.array(embedding, dtype=np.float32)

# --------- Build FAISS Index ---------
def build_index(chunks):
    sample_embedding = embed_text("test")
    dim = len(sample_embedding)
    index = faiss.IndexFlatL2(dim)
    embeddings = [embed_text(chunk) for chunk in chunks]
    index.add(np.array(embeddings))
    return index, embeddings

# --------- Retrieve Relevant Chunks ---------
def retrieve_chunks(query, index, chunks, top_k=3):
    query_vector = embed_text(query).reshape(1, -1)
    D, I = index.search(query_vector, top_k)
    return [chunks[i] for i in I[0]]

# --------- Query LLaMA via Ollama (Streaming) ---------
def query_llama_stream(context, question, model_name=MODEL_NAME):
    prompt = f"Context from PDF:\n{context}\n\nQuestion: {question}\n"

    process = subprocess.Popen(
        ["ollama", "run", model_name],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1
    )

    # Send prompt
    process.stdin.write(prompt)
    process.stdin.close()

    # Nicely formatted streaming output
    print("\n" + "="*60)
    print("🤖 Answer (streaming):")
    print("="*60)

    for line in process.stdout:
        print(line, end="", flush=True)

    print("\n" + "="*60 + "\n")
    process.wait()

# --------- Main Workflow ---------
def main():
    # 1. Extract PDF text and chunk
    text = extract_text(PDF_FILE)
    chunks = chunk_text(text, CHUNK_SIZE)
    print(f"[INFO] PDF split into {len(chunks)} chunks.")

    # 2. Build FAISS index
    print("[INFO] Generating embeddings and building FAISS index...")
    index, _ = build_index(chunks)
    print("[INFO] FAISS index ready.")

    # 3. Chat loop
    print("\n[INFO] You can now ask questions about your PDF. Type 'exit' to quit.")
    while True:
        question = input("\nYour question: ")
        if question.lower() in ["exit", "quit"]:
            break
        relevant_chunks = retrieve_chunks(question, index, chunks, TOP_K)
        context = "\n\n".join(relevant_chunks)
        query_llama_stream(context, question)

if __name__ == "__main__":
    main()
