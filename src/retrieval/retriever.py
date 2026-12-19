# Importing packages
import sys
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_classic.retrievers import MultiVectorRetriever
from langchain_classic.storage import LocalFileStore, create_kv_docstore
from src.entity.config_entity import DocstoreConfig
from src.exception import CustomException

# Creating a function to initialize the retriever
def create_retriever(config: DocstoreConfig = DocstoreConfig()) -> MultiVectorRetriever:
    """
    This function initializes and returns a MultiVectorRetriever. 
    ======================================================================
    ------------
    Parameters:
    ------------
    config: DocstoreConfig - The configuration for the document store.
    
    ------------
    Returns:
    ------------
    retriever: MultiVectorRetriever - This is the initialized retriever 
    instance.
    ======================================================================
    """
    try:
        # Instantiating the embedding function
        embeddings = GoogleGenerativeAIEmbeddings(model=config.embedding_model)
                
        # Instantiating the chroma vector store
        child_chunks_collection = Chroma(
            collection_name=config.collection_name,
            embedding_function=embeddings,
            persist_directory=str(config.vectorstore_dir)
        )
        
        # Creating the local file store for the document store
        docstore = create_kv_docstore(LocalFileStore(config.docstore_dir))
        
        # Creating the retriever
        retriever = MultiVectorRetriever(
            vectorstore=child_chunks_collection,
            docstore=docstore,
            id_key=config.doc_key
        )
        
        return retriever
    
    except Exception as e:
        raise CustomException(e, sys) from e
    