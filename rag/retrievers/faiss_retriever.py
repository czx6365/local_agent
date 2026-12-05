import faiss
import numpy as np

from data.document import Document
from data.embedding import EmbeddingModel
from retrievers.retriever import SearchResult
import json
from pathlib import Path
from dataclasses import asdict
class FAISSRetriever:
    def __init__(self,embedder:EmbeddingModel):
        self.embedder=embedder
        self.documents=[]
        self.index=None

    def build_index(self,documents:list[Document]):
        if not documents:
            raise ValueError("文档列表不能为空")
        vectors = self.embedder.embed_documents(documents)

        vectors=vectors.astype(np.float32)
        demension=vectors.shape[1]
        index=faiss.IndexFlatIP(demension)
        index.add(vectors)
        self.documents=documents.copy()
        self.index=index

    def search(self,query:str,top_k:int=3)->list[SearchResult]:
        if self.index is None:
            raise ValueError("请先建立或加载FAISS索引")
        if top_k <= 0:
            raise ValueError("top_k必须大于0")
        vector=self.embedder.embed_query(query)
        vector=vector.reshape(1,-1).astype(np.float32)
        scores,indices=self.index.search(vector,top_k)
        results=[]
        for idx,score in zip(indices[0],scores[0]):
            # FAISS 在结果不足时使用 -1 填充。
            if idx < 0 or idx >= len(self.documents):
                continue
            documents=self.documents[idx]
            result=SearchResult(documents,score)
            results.append(result)
        return results

    def save_index(self,directory:str)->None:
        if self.index is None:
            raise ValueError("index是None")
        save_dir=Path(directory)
        save_dir.mkdir(parents=True,exist_ok=True)
        index_path = save_dir / "index.faiss"
        documents_path = save_dir / "documents.json"
        documents_data = [asdict(doc) for doc in self.documents]#把 dataclass 对象递归转成字典
        faiss.write_index(self.index,str(index_path))
        with open(documents_path,"w",encoding="utf-8") as f:
            json.dump(documents_data,f,ensure_ascii=False,indent=2)
    
# 1. **`f`**：文件句柄（`open()` 返回的对象，文件打开方式建议 `encoding="utf-8"`）
# 2. **`ensure_ascii=False`**：**中文原样保存，不会转成 `\uXXXX`**；默认 True 会转义中文Python
# 3. **`indent=2`**：格式化美化输出，每层缩进 2 个空格、自动换行，方便阅读；默认 None 是紧凑一行
    def load_index(self,directory:str)->None:
        save_dir=Path(directory)
        index_path = save_dir / "index.faiss"
        documents_path = save_dir / "documents.json"
        if not index_path.is_file():
          raise FileNotFoundError("FAISS 索引文件不存在")
        if not documents_path.is_file():
          raise FileNotFoundError("文档文件不存在")
        index=faiss.read_index(str(index_path))
        with open(documents_path, "r", encoding="utf-8") as f:
           documents_data = json.load(f)
        documents = [Document(**data) for data in documents_data]
        if index.ntotal != len(documents):
            raise ValueError("FAISS索引向量数与文档数量不一致")
        self.index=index
        self.documents=documents