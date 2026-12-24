# Importing packages
import zipfile
import pytest
from pypdf import PdfWriter
from langchain_core.documents import Document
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
    with pytest.raises(ValueError, match="Unsupported file extension"):
        DocumentLoader(tmp_path / file_name).load_documents()
