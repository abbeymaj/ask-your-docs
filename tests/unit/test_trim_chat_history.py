# Importing packages
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from src.utils import trim_chat_history

# Creating a chat history with a given number of turns
def build_history(turns):
    history = []
    for number in range(turns):
        history.append(HumanMessage(f"Question {number}"))
        history.append(AIMessage(f"Answer {number}"))
    return history

# Verifying that a short chat history is not changed
@pytest.mark.unit
def test_short_history_is_kept():
    history = build_history(2)
    assert trim_chat_history(history) == history

# Verifying that an empty chat history is accepted, as on the first turn
@pytest.mark.unit
def test_empty_history():
    assert trim_chat_history([]) == []

# Verifying that only the newest messages are kept, starting with a question
@pytest.mark.unit
@pytest.mark.parametrize("max_tokens", range(20, 60, 5))
def test_long_history_keeps_newest_whole_turns(max_tokens):
    history = build_history(20)
    trimmed = trim_chat_history(history, max_tokens=max_tokens)

    assert 0 < len(trimmed) < len(history)
    assert trimmed == history[-len(trimmed):]
    assert trimmed[0].type == "human"
    # The original list should not be changed
    assert len(history) == 40
