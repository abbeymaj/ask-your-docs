# Importing packages
import sys
from langchain_core.output_parsers import StrOutputParser
from src.graph.state import RAGState
from src.prompts.rag_prompts import REWRITE_PROMPT_TEMPLATE
from src.exception import CustomException

# Creating the node to rewrite the user's question
def create_rewrite_node(llm):
    """
    This function creates the node that is responsible for rewriting the user's question.
    The node takes the user's original question and creates a rewritten version that is
    more suitable to extract context from the Chroma vector store.
    The node will update "refined_question" in the State.
    ==============================================================================
    --------------
    Parameters:
    --------------
    llm: The language model used for rewriting the user's question.
    
    --------------
    Returns:
    --------------
    rewrite_node: The created rewrite node.
    ==============================================================================
    """
    # Creating the rewrite chain
    rewrite_chain = REWRITE_PROMPT_TEMPLATE | llm | StrOutputParser()
    
    # Creating a nested function to rewrite the user's question
    def rewrite_question(state: RAGState):
        """
        This function rewrites the user's original question and updates the State.
        """
        try:
            # Fetching the user's original question from the state
            question = state["question"]
            
            # Rewriting the user's question using the rewrite chain
            result = rewrite_chain.invoke({"question": question})
            
            return {"refined_question": result}
        
        except Exception as e:
            raise CustomException(e, sys) from e
    
    return rewrite_question

# Creating the node to retrieve context from the Chroma vector store
def create_context_retrieval_node(retriever):
    def retrieve_context(state: RAGState):
        """
        This function retrieves context from the Chroma vector store based on the 
        refined question in the State.
        """
        try:
            # Fetching the refined question from the state
            refined_question = state["refined_question"]
            
            # Retrieving the context from the Chroma vector store
            context = retriever.invoke(refined_question)
            
            return {"context": context}
        
        except Exception as e:
            raise CustomException(e, sys) from e
    
    return retrieve_context