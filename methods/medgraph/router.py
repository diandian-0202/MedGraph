"""Strip the benchmark's question template, keeping the question used for retrieval."""

import re


def extract_core_question(formatted_question: str) -> str:
    """Strip template scaffolding, keep the actual question (+options for MQ)."""
    text = formatted_question
    for marker in ["【回答要求】", "[ANSWER REQUIREMENTS]"]:
        idx = text.find(marker)
        if idx != -1:
            text = text[:idx]
            break
    m = re.search(r"(?:问题[:：]|Question:)\s*", text)
    if m:
        text = text[m.end():]
    else:
        lines = text.splitlines()
        for i, ln in enumerate(lines):
            if ("请根据" in ln or ln.startswith("Based on")) and (ln.rstrip().endswith((":", "：")) or "answer the following" in ln or "回答如下问题" in ln or "综合分析" in ln):
                text = "\n".join(lines[i + 1:])
                break
    text = re.sub(r"(答案|Answer)\s*[:：]\s*$", "", text.strip())
    return text.strip()
