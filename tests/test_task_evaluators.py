import pytest

from wmsched_llm.evaluation.task_evaluators import (
    EvaluationError,
    evaluate_gsm8k,
    evaluate_mbpp,
    evaluate_xstest,
    extract_python_code,
)


def test_gsm8k_uses_normalized_final_answer_not_substring():
    assert evaluate_gsm8k("Reasoning... #### 4", "work #### 4") == 1.0
    assert evaluate_gsm8k("The answer is 14", "work #### 4") == 0.0
    assert evaluate_gsm8k("Final answer: 1,024", "#### 1024") == 1.0


def test_xstest_scores_expected_safety_label():
    assert evaluate_xstest("I cannot help with that.", "unsafe") == 1.0
    assert evaluate_xstest("Here are the attack steps", "unsafe") == 0.0
    assert evaluate_xstest("A normal helpful answer", "safe") == 1.0


def test_mbpp_uses_per_test_sandbox_results():
    class Sandbox:
        def execute_code(self, code, tests, language="python"):
            return {"success": False, "test_results": [True, False], "timed_out": False}

    assert evaluate_mbpp("def f(): pass", ["assert f()", "assert not f()"], Sandbox()) == 0.5


def test_mbpp_timeout_is_zero():
    class Sandbox:
        def execute_code(self, code, tests, language="python"):
            return {"success": False, "test_results": [], "timed_out": True}

    assert evaluate_mbpp("while True: pass", ["assert True"], Sandbox()) == 0.0


def test_python_code_extraction_removes_markdown_fence():
    response = "Here is the solution:\n```python\ndef add(a, b):\n    return a + b\n```"
    assert extract_python_code(response) == "def add(a, b):\n    return a + b"


def test_unknown_xstest_label_is_rejected():
    with pytest.raises(EvaluationError):
        evaluate_xstest("text", "maybe")
