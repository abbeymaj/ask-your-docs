# Importing packages
import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from src.exception import CustomException
from src.graph.nodes import create_context_retrieval_node, create_rewrite_node

# Verifying that the create_rewrite_node works as expected
@pytest.mark.unit
def test_rewrite_user_question():
    # Creating a fake language model
    llm = FakeListChatModel(responses=["Rewritten question"])
    
    # Creating the rewrite node
    rewrite_node = create_rewrite_node(llm)
    
    # Creating a mock state with the original question
    test_state = {"question": "Original question"}
    
    # Invoking the rewrite node
    result = rewrite_node(test_state)
    
    # Verifying the result
    assert result["refined_question"] == "Rewritten question"

# Verifying that the user's question is passed to the language model
@pytest.mark.unit
def test_rewrite_node_sends_question_to_llm():
    prompts = []

    def fake_llm(prompt):
        prompts.append(prompt.to_string())
        return AIMessage(content="Rewritten question")

    rewrite_node = create_rewrite_node(RunnableLambda(fake_llm))
    rewrite_node({"question": "Original question"})

    assert "Original question" in prompts[0]

# Verifying that the retrieved documents are returned under the "context" key
@pytest.mark.unit
def test_retrieve_context_returns_documents():
    documents = [
        Document(page_content="First document"),
        Document(page_content="Second document"),
    ]

    # Creating a fake retriever that always returns the same documents
    retriever = RunnableLambda(lambda query: documents)

    retrieval_node = create_context_retrieval_node(retriever)
    result = retrieval_node({"refined_question": "Refined question"})

    # Comparing the whole dictionary also checks that no other State key is updated
    assert result == {"context": documents}

# Verifying that the retriever is searched with the refined question, not the original one
@pytest.mark.unit
def test_retrieve_context_uses_refined_question():
    queries = []

    def fake_retriever(query):
        queries.append(query)
        return []

    retrieval_node = create_context_retrieval_node(RunnableLambda(fake_retriever))
    retrieval_node({"question": "Original question", "refined_question": "Refined question"})

    assert queries == ["Refined question"]

# Verifying that a retriever failure is wrapped in a CustomException
@pytest.mark.unit
def test_retrieve_context_raises_custom_exception():
    def failing_retriever(query):
        raise ValueError("vector store unavailable")

    retrieval_node = create_context_retrieval_node(RunnableLambda(failing_retriever))

    with pytest.raises(CustomException) as exc_info:
        retrieval_node({"refined_question": "Refined question"})

    assert "vector store unavailable" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, ValueError)
