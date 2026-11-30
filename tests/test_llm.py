from llm import last_json_object

def test_takes_last_object_after_think():
    raw = '<think>{"score": 9}</think> code {a: b} then {"score": 0.5, "deductions": []}'
    assert last_json_object(raw, "score") == {"score": 0.5, "deductions": []}

def test_ignores_objects_without_key():
    assert last_json_object('{"score": 1} {"x": 2}', "score") == {"score": 1}

def test_raises_without_object():
    import pytest
    with pytest.raises(ValueError):
        last_json_object("no json here", "criteria")

def test_system_prompt_names_no_course():
    import ta_agent
    assert "this course" in ta_agent.SYSTEM
