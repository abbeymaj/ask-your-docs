# Importing packages
from dataclasses import dataclass
from pathlib import Path

# Defining the root directory for the project
ROOT_DIR = Path(__file__).parents[2]

# Creating the configuration for the document store
@dataclass(frozen=True)
class DocstoreConfig():
    documents_dir: Path = ROOT_DIR / "data" / "documents"
    docstore_dir: Path = ROOT_DIR / "artifacts" / "docstore"
    vectorstore_dir: Path = ROOT_DIR / "artifacts" / "vectorstore"
    collection_name: str = "query_docs"
    embedding_model: str ="gemini-embedding-001"
    doc_key: str = "doc_id"