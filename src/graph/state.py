# Importing packages
from typing import TypedDict
from langchain_core.documents import Document

# Defining the state structure for the graph
class RAGState(TypedDict):
    question:str
    refined_question:str
    context:list[Document]
    answer:str