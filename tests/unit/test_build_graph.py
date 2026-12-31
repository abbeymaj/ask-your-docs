# Importing packages
import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from src.exception import CustomException
from src.graph.builder import build_graph
from src.prompts.rag_prompts import ANSWER_PROMPT_TEMPLATE
from src.utils import MAX_HISTORY_TOKENS

# Creating a graph with fake models that record the messages they receive (without the system message)
def build_test_graph(fail_on=None):
    rewrite_calls = []
    chatbot_calls = []

    def fake_rewrite_llm(prompt):
        rewrite_calls.append([message.content for message in prompt.to_messages()[1:]])
        return AIMessage(content="Refined question")

    def fake_chatbot(prompt):
        messages = [message.content for message in prompt.to_messages()[1:]]
        if messages[-1] == fail_on:
            raise ValueError("model unavailable")
        chatbot_calls.append(messages)
        return AIMessage(content=f"Answer to {messages[-1]}")

    retriever = RunnableLambda(lambda query: [Document(page_content=f"Result for {query}")])
    graph = build_graph(
        RunnableLambda(fake_rewrite_llm),
        retriever,
        ANSWER_PROMPT_TEMPLATE,
        RunnableLambda(fake_chatbot),
    )
    return graph, rewrite_calls, chatbot_calls

# Asking the graph a question in a given conversation
def ask(graph, question, thread_id="A"):
    return graph.invoke({"question": question}, {"configurable": {"thread_id": thread_id}})

# Verifying that the nodes run in order and fill in the State
@pytest.mark.unit
def test_graph_returns_answer():
    graph, _, _ = build_test_graph()
    result = ask(graph, "First")

    assert result["refined_question"] == "Refined question"
    assert result["context"][0].page_content == "Result for Refined question"
    assert result["answer"] == "Answer to First"

# Verifying that both models see the earlier turns of the same conversation
@pytest.mark.unit
def test_graph_remembers_same_thread():
    graph, rewrite_calls, chatbot_calls = build_test_graph()
    ask(graph, "First")
    ask(graph, "Second")

    expected = ["First", "Answer to First", "Second"]
    assert rewrite_calls[1] == expected
    assert chatbot_calls[1] == expected

# Verifying that one conversation cannot see another
@pytest.mark.unit
def test_graph_separates_threads():
    graph, rewrite_calls, chatbot_calls = build_test_graph()
    ask(graph, "From A", "A")
    ask(graph, "From B", "B")

    assert rewrite_calls[1] == ["From B"]
    assert chatbot_calls[1] == ["From B"]

# Verifying that a failed turn is not saved to the chat history
@pytest.mark.unit
def test_graph_does_not_save_failed_turn():
    graph, rewrite_calls, _ = build_test_graph(fail_on="Failed")
    with pytest.raises(CustomException):
        ask(graph, "Failed")
    ask(graph, "Second")

    assert rewrite_calls[1] == ["Second"]

# Verifying that a missing thread ID raises an error before any model is called
@pytest.mark.unit
def test_graph_requires_thread_id():
    graph, rewrite_calls, _ = build_test_graph()
    with pytest.raises(ValueError, match="thread_id"):
        graph.invoke({"question": "First"})

    assert rewrite_calls == []

# Verifying that old turns are not sent to either model in a long chat, but are kept in the State
@pytest.mark.unit
def test_graph_trims_long_chat():
    graph, rewrite_calls, chatbot_calls = build_test_graph()
    # Each question alone is roughly half of the limit (about 4 characters per token)
    padding = "x" * (MAX_HISTORY_TOKENS * 2)
    for number in range(4):
        result = ask(graph, f"Q{number} {padding}")
    ask(graph, "Last")

    for calls in (rewrite_calls, chatbot_calls):
        assert not any("Q0" in content for content in calls[-1])
        assert calls[-1][-1] == "Last"
    assert len(result["messages"]) == 8
