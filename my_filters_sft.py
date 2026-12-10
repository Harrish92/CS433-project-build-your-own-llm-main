"""
Filters for the SFT data config (configs/data/sft.json).
"""


def short_python_function(document, record):
    """Keep short answers made of plain Python functions, the form MBPP asks for (drops classes and long scripts)."""
    answer = document["messages"][-1]["content"]
    return "```python" in answer and "def " in answer and "class " not in answer and len(answer) <= 1500
