# Importing packages
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from src.graph.nodes import create_rewrite_node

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