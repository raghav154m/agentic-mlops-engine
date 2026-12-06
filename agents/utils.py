"""Helpers shared by the LLM agents."""
from pathlib import Path


def clean_extracted_code(raw_text: str) -> str:
    """Pull the Python code out of an LLM reply.

    Handles reasoning blocks (``</think>``), fenced code blocks and stray
    markdown lines that some models add around the code.
    """
    text = str(raw_text)
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    if "```python" in text:
        text = text.split("```python")[1].split("```")[0]
    elif "```" in text:
        text = text.split("```")[1].split("```")[0]

    cleaned_lines = []
    for line in text.strip().split("\n"):
        stripped = line.strip()
        if stripped in ("...", "…") or stripped.startswith(("* ", "- ", "### ", "## ", "**Note:", "Note:")):
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def save_script(code: str, output_path: str) -> str:
    """Write generated code to disk, creating parent folders, and return the path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")
    return str(path)


def tail(text: str, max_chars: int = 4000) -> str:
    """Keep the end of a long log, where Python puts the actual error."""
    text = text or ""
    return text if len(text) <= max_chars else "...(truncated)...\n" + text[-max_chars:]
