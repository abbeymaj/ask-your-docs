# Importing packages
import pytest
from unittest.mock import MagicMock
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_classic.retrievers import MultiVectorRetriever
from src.entity.config_entity import DocstoreConfig
from src.exception import CustomException
from src.retrieval import retriever as retriever_module
from src.retrieval.retriever import create_retriever


# Creating a config that points at a temporary folder, so tests never touch the real artifacts/
@pytest.fixture
def test_config(tmp_path):
    return DocstoreConfig(
        docstore_dir=tmp_path / "docstore",
        vectorstore_dir=tmp_path / "vectorstore",
        collection_name="test_collection",
        embedding_model="fake-embedding-model",
        doc_key="doc_id",
    )


# Replacing the Google embeddings with a fake one, so no API key or network is needed
@pytest.fixture
def fake_embeddings(monkeypatch):
    mock_embeddings_class = MagicMock(return_value=DeterministicFakeEmbedding(size=16))
    monkeypatch.setattr(retriever_module, "GoogleGenerativeAIEmbeddings", mock_embeddings_class)
    return mock_embeddings_class


# Verifying that the function returns a MultiVectorRetriever
@pytest.mark.unit
def test_create_retriever_returns_multivector_retriever(test_config, fake_embeddings):
    retriever = create_retriever(test_config)
    assert isinstance(retriever, MultiVectorRetriever)


# Verifying that the config values are passed through to the retriever's components
@pytest.mark.unit
def test_create_retriever_uses_config_values(test_config, fake_embeddings):
    retriever = create_retriever(test_config)
    fake_embeddings.assert_called_once_with(model="fake-embedding-model")
    assert retriever.id_key == "doc_id"
    assert retriever.vectorstore._collection.name == "test_collection"


# Verifying that a parent document can be stored and then retrieved through a child chunk
@pytest.mark.unit
def test_create_retriever_returns_parent_document(test_config, fake_embeddings):
    retriever = create_retriever(test_config)

    parent = Document(page_content="Full parent document about cats.")
    child = Document(page_content="cats", metadata={"doc_id": "parent-1"})
    retriever.vectorstore.add_documents([child])
    retriever.docstore.mset([("parent-1", parent)])

    results = retriever.invoke("cats")

    assert len(results) == 1
    assert results[0].page_content == "Full parent document about cats."


# Verifying that any failure is wrapped in a CustomException
@pytest.mark.unit
def test_create_retriever_raises_custom_exception(test_config, monkeypatch):
    monkeypatch.setattr(
        retriever_module,
        "GoogleGenerativeAIEmbeddings",
        MagicMock(side_effect=ValueError("missing API key")),
    )

    with pytest.raises(CustomException) as exc_info:
        create_retriever(test_config)

    assert "missing API key" in str(exc_info.value)
