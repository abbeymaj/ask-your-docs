# Importing packages
import sys
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables import RunnableConfig
from src.utils import format_docs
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
    """
    This function creates the node that is response for retrieving the context from the 
    Chroma vector store, based on the refined question in the State.
    The node will update the "context" in the State.
    ==============================================================================
    --------------
    Parameters:
    --------------
    retriever: The retriever used to fetch context from the Chroma vector store.
    
    --------------
    Returns:
    --------------
    retrieve_context: The created context retrieval node.
    ==============================================================================
    """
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

# Creating the response generation node
def create_response_node(prompt, llm):
    """
    This function creates the node that is responsible for generating a response based on the
    context and the original question in the State.
    The node will update the "answer" in the State.
    ==============================================================================
    --------------
    Parameters:
    --------------
    prompt: The prompt template used to generate the response.
    llm: The language model used to generate the response.
    
    --------------
    Returns:
    --------------
    generate_response: The created response generation node.
    ==============================================================================
    """
    # Creating the response chain
    response_chain = prompt | llm
    
    # Creating a store for the chat history of each session
    session_histories: dict[str, ChatMessageHistory] = {}
    
    def generate_response(state: RAGState, config: RunnableConfig):
        """
        This function generates a response based on the context and the original question
        in the State.
        """
        try:
            # Fetching the original question and the context from the State.
            original_question = state["question"]
            docs = state["context"]
            context = format_docs(docs)
            
            # Fetching the session ID, which keeps each user's chat history separate
            configurable = config.get("configurable", {}) if config else {}
            session_id = configurable.get("session_id")
            if not session_id:
                raise ValueError("A session_id is required in config['configurable']")
            
            if session_id not in session_histories:
                session_histories[session_id] = ChatMessageHistory()
                
            chat_history_memory = session_histories[session_id]
            
            # Setting the variables for the response chain
            variables = {
                "retrieved_context": context,
                "question": original_question,
                "chat_history_messages": chat_history_memory.messages
            }
            
            # Generating the response using the response chain and the variables
            response = response_chain.invoke(variables)
            answer = response.text
            
            # Persist the conversation in this session only
            chat_history_memory.add_user_message(original_question)
            chat_history_memory.add_ai_message(answer)
            
            return {"answer": answer}
        
        except Exception as e:
            raise CustomException(e, sys) from e
    
    return generate_response
        