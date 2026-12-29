# Importing packages
import zipfile
import pytest
from unittest.mock import MagicMock
from pypdf import PdfWriter
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from src.entity.config_entity import DocstoreConfig
from src.exception import CustomException
from src.ingestion.ingest import ingest_data
from src.retrieval import retriever as retriever_module
from src.retrieval.retriever import create_retriever
from src.utils import DocumentLoader

WORD_NAMESPACE = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


# Creating a helper that writes a minimal Word document containing the given text
def write_docx(path, text):
    xml = (
        f'<w:document xmlns:w="{WORD_NAMESPACE}"><w:body><w:p><w:r>'
        f"<w:t>{text}</w:t></w:r></w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as docx_file:
        docx_file.writestr("word/document.xml", xml)


# Creating a helper that writes a PDF with the given number of blank pages
def write_pdf(path, pages):
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=100, height=100)
    writer.write(str(path))


# Verifying that a text file is loaded as a single document
@pytest.mark.unit
def test_load_documents_loads_txt(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Hello from a text file.", encoding="utf-8")

    docs = DocumentLoader(file_path).load_documents()

    assert len(docs) == 1
    assert isinstance(docs[0], Document)
    assert docs[0].page_content == "Hello from a text file."


# Verifying that text files are read as UTF-8, whatever the system's default encoding is
@pytest.mark.unit
def test_load_documents_reads_txt_as_utf8(tmp_path):
    text = "caf\u00e9 \u201cquoted\u201d \u4f60\u597d"
    file_path = tmp_path / "sample.txt"
    file_path.write_bytes(text.encode("utf-8"))

    # The CI runner already defaults to UTF-8, so the loader argument is checked as well
    _, loader_kwargs = DocumentLoader(file_path).document_loader_extensions()[".txt"]
    assert loader_kwargs == {"encoding": "utf-8"}

    docs = DocumentLoader(file_path).load_documents()
    assert docs[0].page_content == text


# Verifying that a Word document is loaded as a single document
@pytest.mark.unit
def test_load_documents_loads_docx(tmp_path):
    file_path = tmp_path / "sample.docx"
    write_docx(file_path, "Hello from Word.")

    docs = DocumentLoader(file_path).load_documents()

    assert len(docs) == 1
    assert docs[0].page_content == "Hello from Word."


# Verifying that a PDF is loaded as one document per page
@pytest.mark.unit
def test_load_documents_loads_pdf_one_document_per_page(tmp_path):
    file_path = tmp_path / "sample.pdf"
    write_pdf(file_path, pages=2)

    docs = DocumentLoader(file_path).load_documents()

    assert [doc.metadata["page"] for doc in docs] == [0, 1]


# Verifying that the file path can also be given as a string
@pytest.mark.unit
def test_load_documents_accepts_string_path(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Hello", encoding="utf-8")

    docs = DocumentLoader(str(file_path)).load_documents()

    assert docs[0].page_content == "Hello"


# Verifying that the case of the file extension does not matter
@pytest.mark.unit
@pytest.mark.parametrize("file_name", ["sample.TXT", "sample.Txt"])
def test_load_documents_ignores_extension_case(tmp_path, file_name):
    file_path = tmp_path / file_name
    file_path.write_text("Hello", encoding="utf-8")

    docs = DocumentLoader(file_path).load_documents()

    assert docs[0].page_content == "Hello"


# Verifying that unsupported files, including the old .doc format, raise a clear error
@pytest.mark.unit
@pytest.mark.parametrize("file_name", ["sample.doc", "sample.md", "sample"])
def test_load_documents_rejects_unsupported_extension(tmp_path, file_name):
    with pytest.raises(CustomException, match="Unsupported file extension"):
        DocumentLoader(tmp_path / file_name).load_documents()


# Creating a config that points at temporary folders, so tests never touch the real data/ or artifacts/
@pytest.fixture
def test_config(tmp_path):
    documents_dir = tmp_path / "documents"
    documents_dir.mkdir()
    return DocstoreConfig(
        documents_dir=documents_dir,
        docstore_dir=tmp_path / "artifacts" / "docstore",
        vectorstore_dir=tmp_path / "artifacts" / "vectorstore",
        collection_name="test_collection",
        embedding_model="fake-embedding-model",
        doc_key="doc_id",
    )


# Replacing the Google embeddings with a fake one, so no API key or network is needed
@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch):
    monkeypatch.setattr(
        retriever_module,
        "GoogleGenerativeAIEmbeddings",
        MagicMock(return_value=DeterministicFakeEmbedding(size=16)),
    )


# Creating a helper that writes a text document into the documents folder
def write_txt(config, name, text):
    (config.documents_dir / name).write_text(text, encoding="utf-8")


# Creating a helper that reads back everything that was stored
def read_stores(config):
    retriever = create_retriever(config)
    children = retriever.vectorstore.get()
    parent_ids = list(retriever.docstore.yield_keys())
    parents = dict(zip(parent_ids, retriever.docstore.mget(parent_ids)))
    return children, parents


# Verifying that every file is ingested, and that .gitkeep and sub-folders are skipped
@pytest.mark.unit
def test_ingest_data_stores_every_document(test_config):
    write_txt(test_config, "cats.txt", "All about cats.")
    write_txt(test_config, "dogs.txt", "All about dogs.")
    write_txt(test_config, ".gitkeep", "")
    (test_config.documents_dir / "subfolder").mkdir()

    ingest_data(test_config)

    children, parents = read_stores(test_config)
    expected = ["All about cats.", "All about dogs."]
    assert sorted(children["documents"]) == expected
    assert sorted(doc.page_content for doc in parents.values()) == expected


# Verifying that a long document is split, and that each child chunk points to the parent containing it
@pytest.mark.unit
def test_ingest_data_links_children_to_parents(test_config):
    write_txt(test_config, "long.txt", " ".join(f"word{i}" for i in range(1500)))

    ingest_data(test_config)

    children, parents = read_stores(test_config)
    assert len(parents) > 1
    assert len(children["documents"]) > len(parents)
    assert all(len(doc.page_content) <= 3000 for doc in parents.values())
    assert all(len(text) <= 1000 for text in children["documents"])

    for text, metadata in zip(children["documents"], children["metadatas"]):
        assert text in parents[metadata["doc_id"]].page_content
    assert {metadata["doc_id"] for metadata in children["metadatas"]} == set(parents)


# Verifying that re-running replaces the old data instead of duplicating it
@pytest.mark.unit
def test_ingest_data_replaces_old_data(test_config):
    write_txt(test_config, "sample.txt", "Old text.")
    ingest_data(test_config)

    write_txt(test_config, "sample.txt", "New text.")
    ingest_data(test_config)

    children, parents = read_stores(test_config)
    assert children["documents"] == ["New text."]
    assert [doc.page_content for doc in parents.values()] == ["New text."]


# Verifying that nothing is lost when there is more than one batch (1000 chunks)
@pytest.mark.unit
def test_ingest_data_ingests_multiple_batches(test_config):
    words = [f"word{i}" for i in range(120_000)]
    write_txt(test_config, "large.txt", " ".join(words))

    ingest_data(test_config)

    children, _ = read_stores(test_config)
    assert len(children["documents"]) > 1000
    assert set(" ".join(children["documents"]).split()) == set(words)


# Verifying that bad input raises a clear error, and leaves the previously ingested data untouched
@pytest.mark.unit
@pytest.mark.parametrize(
    "file_name, text, message",
    [
        (None, None, "No documents found"),
        ("blank.txt", "", "No text could be extracted"),
        ("notes.md", "Hello", "Unsupported file extension"),
    ],
)
def test_ingest_data_bad_input_keeps_old_data(test_config, file_name, text, message):
    write_txt(test_config, "good.txt", "Good text.")
    ingest_data(test_config)

    (test_config.documents_dir / "good.txt").unlink()
    if file_name:
        write_txt(test_config, file_name, text)

    with pytest.raises(CustomException, match=message):
        ingest_data(test_config)

    children, parents = read_stores(test_config)
    assert children["documents"] == ["Good text."]
    assert [doc.page_content for doc in parents.values()] == ["Good text."]


# Verifying that a failure part-way through (e.g. an API quota error) keeps the old data and removes the partial new data
@pytest.mark.unit
def test_ingest_data_embedding_failure_keeps_old_data(test_config, monkeypatch):
    write_txt(test_config, "sample.txt", "Old text.")
    ingest_data(test_config)

    # The first batch is embedded successfully, and the second one fails
    embeddings = DeterministicFakeEmbedding(size=16)
    failing_embeddings = MagicMock()
    failing_embeddings.embed_documents.side_effect = [
        embeddings.embed_documents(["text"] * 1000),
        RuntimeError("quota exceeded"),
    ]
    monkeypatch.setattr(
        retriever_module,
        "GoogleGenerativeAIEmbeddings",
        MagicMock(return_value=failing_embeddings),
    )
    write_txt(test_config, "sample.txt", " ".join(f"word{i}" for i in range(120_000)))

    with pytest.raises(CustomException, match="quota exceeded"):
        ingest_data(test_config)

    assert failing_embeddings.embed_documents.call_count == 2
    children, parents = read_stores(test_config)
    assert children["documents"] == ["Old text."]
    assert [doc.page_content for doc in parents.values()] == ["Old text."]
