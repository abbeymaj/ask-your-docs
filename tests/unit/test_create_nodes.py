# Importing packages
import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from src.exception import CustomException
from src.graph.nodes import (
    create_context_retrieval_node,
    create_response_node,
    create_rewrite_node,
)
from src.prompts.rag_prompts import ANSWER_PROMPT_TEMPLATE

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

# Creating a response node with a fake language model that records the messages it receives
def build_response_node(content="Test answer"):
    calls = []

    def fake_llm(prompt):
        calls.append(prompt.to_messages())
        return AIMessage(content=content)

    return create_response_node(ANSWER_PROMPT_TEMPLATE, RunnableLambda(fake_llm)), calls

# Creating a mock state for the response node
def build_response_state(question="Original question"):
    return {
        "question": question,
        "refined_question": "Refined question",
        "context": [Document(page_content="Document text", metadata={"source": "a.txt"})],
    }

# Creating the config that carries the session ID
def build_config(session_id):
    return {"configurable": {"session_id": session_id}}

# Verifying that the response is returned under the "answer" key
@pytest.mark.unit
def test_generate_response_returns_answer():
    response_node, _ = build_response_node()
    result = response_node(build_response_state(), build_config("A"))

    # Comparing the whole dictionary also checks that no other State key is updated
    assert result == {"answer": "Test answer"}

# Verifying that the context and the original question are passed to the language model
@pytest.mark.unit
def test_generate_response_sends_context_and_question_to_llm():
    response_node, calls = build_response_node()
    response_node(build_response_state(), build_config("A"))

    system_message, human_message = calls[0]
    assert "[Source:a.txt]\nDocument text" in system_message.content
    assert human_message.content == "Original question"

# Verifying that the answer is a string when the model returns a list of content blocks
@pytest.mark.unit
def test_generate_response_converts_content_blocks_to_string():
    response_node, calls = build_response_node([{"type": "text", "text": "Block answer"}])
    result = response_node(build_response_state(), build_config("A"))
    response_node(build_response_state(), build_config("A"))

    assert result == {"answer": "Block answer"}
    # The chat history sent on the second turn should also hold the plain string
    assert calls[1][2].content == "Block answer"

# Verifying that earlier turns in the same session are passed to the language model
@pytest.mark.unit
def test_generate_response_remembers_same_session():
    response_node, calls = build_response_node()
    response_node(build_response_state("First question"), build_config("A"))
    response_node(build_response_state("Second question"), build_config("A"))

    history = [(message.type, message.content) for message in calls[1][1:]]
    assert history == [
        ("human", "First question"),
        ("ai", "Test answer"),
        ("human", "Second question"),
    ]

# Verifying that the chat history of one session is not visible to another session
@pytest.mark.unit
def test_generate_response_separates_sessions():
    response_node, calls = build_response_node()
    response_node(build_response_state("Question from A"), build_config("A"))
    response_node(build_response_state("Question from B"), build_config("B"))

    assert [message.content for message in calls[1][1:]] == ["Question from B"]

# Verifying that a missing session ID raises an error before the language model is called
@pytest.mark.unit
@pytest.mark.parametrize("config", [None, {}, {"configurable": {}}, build_config("")])
def test_generate_response_requires_session_id(config):
    response_node, calls = build_response_node()

    with pytest.raises(CustomException) as exc_info:
        response_node(build_response_state(), config)

    assert "session_id is required" in str(exc_info.value)
    assert calls == []

# Verifying that a failed turn is wrapped in a CustomException and not saved to the history
@pytest.mark.unit
def test_generate_response_failure_is_not_saved():
    calls = []

    def flaky_llm(prompt):
        calls.append(prompt.to_messages())
        if len(calls) == 1:
            raise ValueError("model unavailable")
        return AIMessage(content="Test answer")

    response_node = create_response_node(ANSWER_PROMPT_TEMPLATE, RunnableLambda(flaky_llm))

    with pytest.raises(CustomException) as exc_info:
        response_node(build_response_state("Failed question"), build_config("A"))
    response_node(build_response_state("Second question"), build_config("A"))

    assert "model unavailable" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, ValueError)
    assert [message.content for message in calls[1][1:]] == ["Second question"]
