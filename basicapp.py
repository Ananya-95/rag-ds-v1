from pathlib import Path
import sys

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama

DOCS_DIR = "./docs"

Settings.embed_model = HuggingFaceEmbedding(
    model_name = "BAAI/bge-small-en-v1.5"
)

Settings.llm=Ollama(
    model = "llama3.2:1b",
    request_timeout = 120.0,
)


if not Path(DOCS_DIR).exists():
    raise FileNotFoundError("docs folder not found")

documents = SimpleDirectoryReader(
    input_dir=DOCS_DIR,
    required_exts=[".pdf"],
).load_data()


index = VectorStoreIndex.from_documents(documents)

query_engine = index.as_query_engine()

query = " ".join(sys.argv[1:]) or "What is this document about?"
response = query_engine.query(query)

print(response)



