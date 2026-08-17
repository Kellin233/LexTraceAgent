"""Meaning-preserving tokenization for mixed-language documents."""

from __future__ import annotations

import re
import unicodedata


def normalize_search_text(value: str) -> str:
    """只做不会改变合同含义的轻量规范化。"""

    value = unicodedata.normalize("NFKC", value or "")
    value = value.replace("\u3000", " ")
    value = re.sub(r"[ \t\r\n]+", " ", value)
    return value.strip().casefold()


def tokenize_search_text(value: str) -> list[str]:
    """生成用于 tsvector 和内存检索的稳定 token。

    jieba 是生产依赖；未安装或分词失败时直接抛出，绝不静默降级——分词失败
    必须报错，而不是伪装成"没有命中"。
    """

    normalized = normalize_search_text(value)
    if not normalized:
        return []
    import jieba

    raw_tokens = jieba.lcut(normalized, HMM=False)
    tokens: list[str] = []
    for raw in raw_tokens:
        token = normalize_search_text(str(raw))
        if not token or token.isspace():
            continue
        # Punctuation-only tokens (apostrophes, parentheses, colons, percent
        # signs) carry no keyword meaning and must not become search tokens.
        if not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", token):
            continue
        # 对连续中文短语保留原词，同时保留二字和三字窗口，弥补用户输入与
        # 合同原文分词边界不一致的情况。
        if re.fullmatch(r"[\u4e00-\u9fff]+", token) and len(token) > 2:
            tokens.append(token)
            tokens.extend(token[index : index + 2] for index in range(len(token) - 1))
            if len(token) >= 3:
                tokens.extend(
                    token[index : index + 3] for index in range(len(token) - 2)
                )
        else:
            tokens.append(token)
    return list(dict.fromkeys(tokens))


def search_text(title: str, heading_path: list[str], content: str) -> str:
    """构造关键词检索文本，附加上下文不作为引用原文。"""

    heading = " / ".join(item for item in heading_path if item.strip())
    return "\n".join(item for item in (title, heading, content) if item.strip())


def token_overlap_score(query: str, text: str) -> float:
    """用于内存仓储和离线测试的可解释关键词分数。"""

    query_tokens = set(tokenize_search_text(query))
    text_tokens = set(tokenize_search_text(text))
    if not query_tokens or not text_tokens:
        return 0.0
    overlap = len(query_tokens & text_tokens) / len(query_tokens)
    normalized_query = normalize_search_text(query)
    normalized_text = normalize_search_text(text)
    exact_bonus = (
        0.35 if normalized_query and normalized_query in normalized_text else 0.0
    )
    return min(1.0, overlap + exact_bonus)


__all__ = [
    "normalize_search_text",
    "search_text",
    "token_overlap_score",
    "tokenize_search_text",
]
