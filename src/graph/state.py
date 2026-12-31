# Importing packages
from typing import Annotated, TypedDict
from langchain_core.documents import Document
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

# Defining the state structure for the graph
class RAGState(TypedDict):
    question:str
    refined_question:str
    context:list[Document]
    answer:str
    # add_messages appends new messages to the chat history instead of replacing it
    messages:Annotated[list[AnyMessage], add_messages]
