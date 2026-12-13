# Import packages
import pytest
from src.prompts.rag_prompts import REWRITE_PROMPT_TEMPLATE
from src.prompts.rag_prompts import ANSWER_PROMPT_TEMPLATE

# Verifying that the rewrite prompt template can be instantiated correctly
@pytest.mark.unit
def test_rewrite_prompt_template():
    assert REWRITE_PROMPT_TEMPLATE is not None
    
# Verifying that the answer prompt template can be instantiated correctly
@pytest.mark.unit
def test_answer_prompt_template():
    assert ANSWER_PROMPT_TEMPLATE is not None