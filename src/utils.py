# Importing packages

import pathlib
from langchain_core.documents import Document
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import TextLoader

# Creating a class to load the documents from different formats
class DocumentLoader():
    """
    This class enables the loading of either Microsoft word documents (docx), text files (UTF-8) or PDF documents.
    """
    # Creating the constructor for the class
    def __init__(self, file_path):
        """
        This is the constructor for the DocumentLoader class. It initializes the file path.
        """
        self.file_path = file_path
    
    # Creating a method to define the allowed extensions
    def document_loader_extensions(self):
        """
        This method lists the allowed document extensions, along with the loader
        class and the loader arguments for each.
        """
        supported_extensions = {
            ".pdf": (PyPDFLoader, {}),
            ".docx": (Docx2txtLoader, {}),
            ".txt": (TextLoader, {"encoding": "utf-8"})
        }
        
        return supported_extensions
    
    # Creating a method to load the documents
    def load_documents(self) -> list[Document]:
        """
        This method loads the documents based on their file extension and returns
        it as a list of documents.
        """
        ext = pathlib.Path(self.file_path).suffix.lower()
        supported_extensions = self.document_loader_extensions()
        if ext not in supported_extensions:
            raise ValueError(f"Unsupported file extension: {ext}. Cannot load this file.")
        loader_class, loader_kwargs = supported_extensions[ext]
        loaded = loader_class(self.file_path, **loader_kwargs)
        docs = loaded.load()
        return docs