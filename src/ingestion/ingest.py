# Importing packages
import sys
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.retrieval.retriever import create_retriever
from src.exception import CustomException
from src.entity.config_entity import DocstoreConfig

# Creating a function to ingest the data into a document store
def ingest_data(config: DocstoreConfig = DocstoreConfig()):
    """
    This function ingests data into a Chroma document store using the 
    provided configuration.
    ======================================================================
    ------------
    Parameters:
    ------------
    config: DocstoreConfig - The configuration for the document store.
    ======================================================================
    """
    try:
        # Creating the document store folder if it does not exist
        config.docstore_dir.mkdir(parents=True, exist_ok=True)
        
        # Instantiating the retriever
        retriever = create_retriever(config)
        
    except Exception as e:
        raise CustomException(e, sys) from e