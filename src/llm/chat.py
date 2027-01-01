# Importing packages
from langchain_google_genai import ChatGoogleGenerativeAI

# Creating a function to initialize the ChatGoogleGenerativeAI model
def initialize_chat_model():
    """
    This function initializes and returns an instance of the ChatGoogleGenerativeAI 
    model.
    =================================================================================
    ----------
    Returns:
    ----------
    llm - An instance of the ChatGoogleGenerativeAI model.
    =================================================================================
    """
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0,
        max_tokens=1024
    )
    
    return llm