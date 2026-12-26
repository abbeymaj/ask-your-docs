# Importing packages
import sys
import uuid
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.retrieval.retriever import create_retriever
from src.exception import CustomException
from src.entity.config_entity import DocstoreConfig
from src.utils import DocumentLoader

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
        
        # Loading every document in the documents folder
        docs = []
        for file_path in sorted(config.documents_dir.iterdir()):
            if file_path.is_file() and file_path.name != ".gitkeep":
                docs.extend(DocumentLoader(file_path).load_documents())
        
        if not docs:
            raise ValueError(f"No documents found in {config.documents_dir}")
        
        # Creating the Parent splitter
        parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=3000
        )
        
        # Creating the child splitter
        child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100
        )
        
        # Creating coarse chunks using the parent splitter
        coarse_chunks = parent_splitter.split_documents(docs)
        
        # Creating the coarse chunks' IDs
        coarse_chunk_ids = [
            str(uuid.uuid4()) for _ in coarse_chunks
        ]
        
        # Creating a placeholder for all child (granular) chunks
        all_granular_chunks = []
        
        # Creating the granular child chunks
        for i, coarse_chunk in enumerate(coarse_chunks):
            coarse_chunk_id = coarse_chunk_ids[i]
            granular_chunks = child_splitter.split_documents([coarse_chunk])
            for granular_chunk in granular_chunks:
                granular_chunk.metadata[config.doc_key] = coarse_chunk_id
                all_granular_chunks.extend([granular_chunk])
        
        if not all_granular_chunks:
            raise ValueError(f"No text could be extracted from {config.documents_dir}")
        
        # Noting the old data, which is only removed once the new data is safely stored
        old_child_ids = retriever.vectorstore.get(include=[])["ids"]
        old_parent_ids = list(retriever.docstore.yield_keys())
        
        # Chroma limits the size of each insert and delete, so both are done in batches
        batch_size = 1000
        new_child_ids = []
        try:
            # Ingesting the coarse chunks in the document store
            retriever.docstore.mset(
                list(zip(coarse_chunk_ids, coarse_chunks))
            )
            
            # Ingesting the granular chunks in the vector store
            for start in range(0, len(all_granular_chunks), batch_size):
                new_child_ids.extend(
                    retriever.vectorstore.add_documents(
                        all_granular_chunks[start:start + batch_size]
                    )
                )
        except Exception:
            # Removing the partly ingested data, so that only the old data remains
            for start in range(0, len(new_child_ids), batch_size):
                retriever.vectorstore.delete(new_child_ids[start:start + batch_size])
            retriever.docstore.mdelete(coarse_chunk_ids)
            raise
        
        # Removing the old data, so that re-running does not create duplicates
        for start in range(0, len(old_child_ids), batch_size):
            retriever.vectorstore.delete(old_child_ids[start:start + batch_size])
        retriever.docstore.mdelete(old_parent_ids)
        
    except Exception as e:
        raise CustomException(e, sys) from e