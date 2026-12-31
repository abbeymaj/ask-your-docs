# Importing packages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from src.graph.state import RAGState
from src.graph.nodes import create_rewrite_node
from src.graph.nodes import create_context_retrieval_node
from src.graph.nodes import create_response_node

# Creating a function to build the graph
def build_graph(
    rewrite_llm,
    retriever,
    rag_prompt,
    chatbot
):
    """
    This function builds and returns a langgraph graph object.
    The graph is constructed with nodes for rewriting queries, retrieving documents, and interacting 
    with the chatbot.

    Every call to the graph needs a thread ID, which keeps each conversation separate:
    graph.invoke({"question": question}, {"configurable": {"thread_id": session_id}})

    The chat history is held in memory by the graph object, so build the graph once and reuse it.
    ============================================================================================================
    ----------------
    Parameters:
    ----------------
    rewrite_llm: The language model used for rewriting queries.
    retriever: The retriever used to fetch relevant documents.
    rag_prompt: The prompt template for the RAG (Retrieval-Augmented Generation) process.
    chatbot: The chatbot instance to handle user interactions.

    ----------------
    Returns:
    ----------------
    graph: CompiledStateGraph - This is the compiled graph object representing the RAG workflow.
    ============================================================================================================
    """
    # Creating and compiling the graph
    builder = StateGraph(RAGState)
    builder.add_node("rewrite_node", create_rewrite_node(rewrite_llm))
    builder.add_node("context_node", create_context_retrieval_node(retriever))
    builder.add_node("response_node", create_response_node(rag_prompt, chatbot))
    builder.add_edge(START, "rewrite_node")
    builder.add_edge("rewrite_node", "context_node")
    builder.add_edge("context_node", "response_node")
    builder.add_edge("response_node", END)

    # The checkpointer saves the State of each thread, so that the chat history is kept between calls
    graph = builder.compile(checkpointer=InMemorySaver())
    
    return graph
    