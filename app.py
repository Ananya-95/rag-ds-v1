import sys
from pathlib import Path

import qdrant_client

from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext,
    Settings,
    PromptTemplate,
)

from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.core.postprocessor import SentenceTransformerRerank


DOCS_DIR = Path("./docs")
COLLECTION_NAME = "chat_with_docs"


def setup_models():
    Settings.embed_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-large-en-v1.5"
    )

    Settings.llm = Ollama(
        model="llama3.2:1b",
        request_timeout=120.0,
    )


def load_documents():
    if not DOCS_DIR.exists():
        raise FileNotFoundError("docs folder not found")

    reader = SimpleDirectoryReader(
        input_dir=str(DOCS_DIR),
        required_exts=[".pdf"],
        recursive=True,
    )

    return reader.load_data()


def create_index(documents):
    client = qdrant_client.QdrantClient(
        host="localhost",
        port=6333,
    )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
    )

    storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
    )

    return VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
    )


def create_query_engine(index):
    prompt = PromptTemplate("""
Context:
---------------------
{context_str}
---------------------

Answer the query using only the context.
If you don't know, say: I don't know.

Query: {query_str}

Answer:
""")

    reranker = SentenceTransformerRerank(
        model="cross-encoder/ms-marco-MiniLM-L-2-v2",
        top_n=3,
    )

    query_engine = index.as_query_engine(
        similarity_top_k=10,
        node_postprocessors=[reranker],
    )

    query_engine.update_prompts({
        "response_synthesizer:text_qa_template": prompt
    })

    return query_engine


def main():
    query = " ".join(sys.argv[1:]) or "What exactly is DSPy?"

    setup_models()

    documents = load_documents()
    index = create_index(documents)
    query_engine = create_query_engine(index)

    response = query_engine.query(query)

    print("\nAnswer:\n")
    print(response)


if __name__ == "__main__":
    main()