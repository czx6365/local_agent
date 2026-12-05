from data.document import Document
from retrievers.retriever import SearchResult
from retrievers.faiss_retriever import FAISSRetriever
from retrievers.BM25_retriever import BM25Retriever
def get_document_id(document: Document) -> tuple:

    return (
        document.metadata["source"],
        document.metadata["chunk_id"]
    )

def reciprocal_rank_fusion(result_lists:list[list[SearchResult]],c:int=60)->list[SearchResult]:
    fused_scores={}
    document_map={}
    for results in result_lists:
        seen=set()
        for rank,result in enumerate(results,start=1):
            document=result.document
            doc_id=get_document_id(document)
            if doc_id in seen:
                continue
            seen.add(doc_id)
            document_map[doc_id] = document

            # 累加RRF分数
            fused_scores[doc_id] = ( 
                fused_scores.get(doc_id, 0.0)
                + 1 / (c + rank)
            )
    fused_results = []

    # 将融合结果重新封装为SearchResult
    for doc_id, score in fused_scores.items():

        result = SearchResult(
            document=document_map[doc_id],
            score=score
        )

        fused_results.append(result)

    # 按照RRF分数排序
    fused_results.sort(
        key=lambda result: result.score,
        reverse=True
    )

    return fused_results
class HybridRetriever:

    def __init__(
        self,
        dense_retriever: FAISSRetriever,
        sparse_retriever: BM25Retriever,
        c: int = 60
    ):

        # 保存两个独立的检索器
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.c = c

    def search(
        self,
        query: str,
        top_k: int = 3,
        candidate_k: int = 5
    ) -> list[SearchResult]:

        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("检索数量必须大于0")

        # 语义检索
        dense_results = self.dense_retriever.search(
            query,
            top_k=candidate_k
        )

        # 关键词检索
        sparse_results = self.sparse_retriever.search(
            query,
            top_k=candidate_k
        )

        # RRF融合
        fused_results = reciprocal_rank_fusion(
            [dense_results, sparse_results],
            c=self.c
        )

        return fused_results[:top_k]