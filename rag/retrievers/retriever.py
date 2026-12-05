import numpy as np
def consin_similarity(a:np.ndarray,b:np.ndarray):
    dot_result=np.dot(a,b)
    a_n=np.linalg.norm(a)
    b_n=np.linalg.norm(b)
    # 防止除以零
    if a_n == 0 or b_n == 0:
        raise ValueError("零向量无法计算余弦相似度")
    score=dot_result/(a_n*b_n)
    return float(score)

def retrieve_top_k(
    query_vector: np.ndarray,
    vectors: np.ndarray,
    top_k: int = 3
) -> list[int]:
    # scores=[]
    # for vector in vectors:
    #     score=consin_similarity(query_vector,vector)
    #     scores.append(score)
    scores = vectors @ query_vector
    indices=np.argsort(scores)[::-1]
    top_indices=indices[:top_k]
    return top_indices.tolist()

from dataclasses import dataclass
from data.document import Document
from data.embedding import EmbeddingModel

@dataclass
class SearchResult:
    document: Document
    score: float

class VectorRetriever:

    def __init__(self, embedder: EmbeddingModel):
        self.embedder=embedder
        self.documents=[]
        self.vectors=None
    def build_index(self,documents:list[Document]):
        # 检查文档是否为空
        if not documents:
            raise ValueError("文档列表不能为空")
        vectors = self.embedder.embed_documents(documents)

        # 保存文档和对应的向量
        self.documents = documents.copy()
        self.vectors = vectors

    def search(self,query:str,top_k:int=3):
        if self.vectors is None:
           raise ValueError("请先调用 build_index() 建立索引")
        embeded_query=self.embedder.embed_query(query)
        scores=self.vectors@embeded_query
        top_indices=np.argsort(scores)[::-1][:top_k]
        results=[]
        for indice in top_indices:
            document=self.documents[indice]
            score=float(scores[indice])
            result=SearchResult(document=document,score=score)
            results.append(result)
        return results
            



