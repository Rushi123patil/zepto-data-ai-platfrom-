import os
import glob
import chromadb
from chromadb.utils import embedding_functions

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "zepto_policies"

def build_index():
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    # Recreate cleanly so re-runs are deterministic
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"}
    )

    doc_paths = sorted(glob.glob("docs/doc_*.txt"))
    ids, documents, metadatas = [], [], []
    for path in doc_paths:
        doc_id = os.path.splitext(os.path.basename(path))[0]  # e.g., "doc_01"
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        ids.append(doc_id)
        documents.append(text)
        metadatas.append({"source": doc_id})

    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    print(f"Indexed {len(ids)} policy documents into '{COLLECTION_NAME}'.")

if __name__ == "__main__":
    build_index()
