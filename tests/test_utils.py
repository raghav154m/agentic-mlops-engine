from agents.utils import clean_extracted_code, tail


def test_code_is_extracted_from_fenced_reply():
    reply = "<think>plan</think>Here you go:\n```python\nimport pandas as pd\nx = 1\n```\nHope this helps"
    assert clean_extracted_code(reply) == "import pandas as pd\nx = 1"


def test_tail_keeps_the_end_of_long_logs():
    log = "a" * 5000 + "KeyError: 'x'"
    assert tail(log, 100).endswith("KeyError: 'x'")
    assert len(tail(log, 100)) < 150
