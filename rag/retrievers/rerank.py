"""Rerank 模块（两种实现，main.py 里二选一接线）：

1. CrossEncoderReranker —— 本地 cross-encoder 精排（保留用于对比实验）
2. LLMReranker —— 用 LLM 做 listwise 重排序（RankGPT 思路，当前使用）

listwise：把全部候选一次性交给 LLM，让它直接输出相关性排序。
优点：不用下载新模型；缺点：慢、费 token、输出格式偶尔不稳定（需要解析兜底）。
"""

import re

from sentence_transformers import CrossEncoder

from core.llm import LLMClient
from retrievers.retriever import SearchResult


class CrossEncoderReranker:
    """交叉编码精排：query+doc 成对输入模型，输出相关性分数"""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        self.model = CrossEncoder(model_name, max_length=512)

    def rerank(self, query: str, results: list[SearchResult], top_k: int = 3) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k必须大于0")
        if not results:
            return []
        pairs = [(query, r.document.content) for r in results]
        scores = self.model.predict(pairs)

        reranked = sorted(zip(results, scores), key=lambda x: x[1], reverse=True)
        return [SearchResult(document=r.document, score=float(s)) for r, s in reranked[:top_k]]


RERANK_PROMPT = """你是检索排序专家。请根据用户问题，对下列文档片段按相关性从高到低排序。

用户问题：{query}

候选片段：
{candidates}

只输出排序后的编号，用 > 连接，例如：3 > 1 > 2。不要输出任何其他内容。"""


class LLMReranker:
    """用 LLM 对候选集做 listwise 重排序"""

    def __init__(self, llm: LLMClient, max_chars: int = 200):
        self.llm = llm
        self.max_chars = max_chars

    def rerank(self, query: str, results: list[SearchResult], top_k: int = 3) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k必须大于0")
        if not results:
            return []

        # 构造带编号的候选列表，每条截断以省 token
        candidates_str = "\n".join(
            f"[{i + 1}] {r.document.content[:self.max_chars]}"
            for i, r in enumerate(results)
        )
        prompt = RERANK_PROMPT.format(
            query=query,
            candidates=candidates_str,
        )
        answer = self.llm.generate([{"role": "user", "content": prompt}])

        # 解析 LLM 输出的编号，如 "3 > 1 > 2" -> [2, 0, 1]
        order = [int(x) - 1 for x in re.findall(r"\d+", answer)]
        order = [i for i in order if 0 <= i < len(results)]  # 滤掉幻觉编号
        order = list(dict.fromkeys(order))  # 去重

        # 兜底：LLM 漏掉的候选按原检索顺序补到后面，保证始终返回 top_k 条
        for i in range(len(results)):
            if i not in order:
                order.append(i)

        return [results[i] for i in order[:top_k]]
