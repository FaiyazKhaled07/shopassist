"""
RAG (Retrieval-Augmented Generation) for ShopNest policy documents.

Steps:
1. Load the markdown policy files from data/policies
2. Split each file into chunks, one per "## section"
3. Turn each chunk into an embedding (a list of numbers that captures meaning)
4. Store the embeddings in a Chroma vector database (folder: chroma_db/)
5. Search: find the chunks whose meaning is closest to a question

Build the index and run test searches:
    python -m app.rag
"""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
POLICIES_DIR = PROJECT_ROOT / "data" / "policies"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "shopnest_policies"

# Small, fast, free embedding model that runs on your laptop (CPU is fine).
# It is downloaded automatically the first time (~90 MB).
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_embeddings = None


def get_embeddings():
    """Load the embedding model once and reuse it (loading is slow)."""
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embeddings


def load_policy_chunks():
    """Read every policy file and split it into one chunk per '##' section."""
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "policy"), ("##", "section")]
    )
    chunks = []
    for path in sorted(POLICIES_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for chunk in splitter.split_text(text):
            policy = chunk.metadata.get("policy", "")
            section = chunk.metadata.get("section", "")
            # Put the titles inside the text too, so the search "sees" them
            content = f"{policy} - {section}\n{chunk.page_content}"
            chunks.append(
                Document(
                    page_content=content,
                    metadata={"source": path.name, "policy": policy, "section": section},
                )
            )
    return chunks


def build_index():
    """Create (or re-create) the vector database from the policy files."""
    chunks = load_policy_chunks()
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
    )
    vector_store.reset_collection()  # start fresh so we never store duplicates
    vector_store.add_documents(chunks)
    return vector_store, len(chunks)


def get_vector_store():
    """Open the existing vector database (run build_index first)."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
    )


def search_policies(query, k=3):
    """Return the k policy sections most relevant to the query."""
    results = get_vector_store().similarity_search_with_score(query, k=k)
    return [
        {
            "source": doc.metadata["source"],
            "section": doc.metadata["section"],
            "text": doc.page_content,
            "distance": round(score, 3),  # lower = more similar
        }
        for doc, score in results
    ]


if __name__ == "__main__":
    print("Building index from", POLICIES_DIR)
    _, n_chunks = build_index()
    print(f"Indexed {n_chunks} policy sections into {CHROMA_DIR}\n")

    test_questions = [
        "How many days do I have to return an item?",
        "Can I return honey if I changed my mind?",
        "How long does a bKash refund take?",
        "What is the delivery charge inside Dhaka?",
    ]
    for question in test_questions:
        print("Q:", question)
        for hit in search_policies(question, k=2):
            print(f"   [{hit['distance']}] {hit['source']} -> {hit['section']}")
        print()