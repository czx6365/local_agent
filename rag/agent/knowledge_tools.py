SEARCH_KNOWLEDGE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_knowledge",
        "description": (
            "查询企业内部知识库，获取与问题相关的原始文档证据。"
            "适用于员工制度、报销标准、请假政策等问题。"
            "需要查询公司内部事实时使用该工具。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "需要检索的问题或关键词",
                    "minLength": 1
                }
            },
            "required": ["query"],
            "additionalProperties": False
        }
    }
}
from retrievers.hybrid_retriever import HybridRetriever
from retrievers.rerank import LLMReranker
from typing import Callable


def create_search_knowledge(
    retriever: HybridRetriever,
    reranker: LLMReranker
) -> Callable[[str], list[dict]]:

    def search_knowledge(query: str) -> list[dict]:

        # TODO 1：检查query是否为空
        if not isinstance(query, str) or not query.strip():
           raise ValueError("query必须为非空字符串")

        # TODO 2：调用HybridRetriever获取候选文档
        # top_k=5, candidate_k=5
        candidates=retriever.search(query=query,top_k=5,candidate_k=5)
        # TODO 3：调用reranker.rerank()
        # 保留最终Top-3
        final_cans=reranker.rerank(query=query,results=candidates,top_k=3)

        # TODO 4：创建空列表evidence
        evidence=[]

        # TODO 5：遍历重排序后的SearchResult
        for can in final_cans:

            # 提取Document对象
            doc=can.document

            # 提取content、source、chunk_id
            item={"source":doc.metadata["source"],
                  "chunk_id": doc.metadata["chunk_id"],
        "content": doc.content}

            # 构造字典并加入evidence
            evidence.append(item)

        # TODO 6：返回evidence
        return evidence


    # 返回内部函数对象
    return search_knowledge