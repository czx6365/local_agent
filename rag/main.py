from pathlib import Path

from data.loader import load_directory
from data.splitter import split_documents
from data.embedding import EmbeddingModel
from retrievers.faiss_retriever import FAISSRetriever
from retrievers.BM25_retriever import BM25Retriever
from retrievers.hybrid_retriever import HybridRetriever

from core.llm import LLMClient
from retrievers.rerank import LLMReranker
from agent.agent_runtime import AgentRuntime
from agent.tool_registry import ToolRegistry

from agent.tools import (
    MULTIPLY_SCHEMA,
    ADD_SCHEMA,
    multiply,
    add
)

from agent.knowledge_tools import (
    SEARCH_KNOWLEDGE_SCHEMA,
    create_search_knowledge
)

def create_agent() -> AgentRuntime:

    # ========================
    # 1. 初始化Embedding模型
    # ========================

    print("正在初始化Embedding模型...")
    embedder = EmbeddingModel()
    dense_retriever = FAISSRetriever(embedder)
    project_dir = Path(__file__).resolve().parent.parent
    index_dir = project_dir / "data/index"
    index_path = index_dir / "index.faiss"
    documents_path = index_dir / "documents.json"

    # ========================
    # 2. 加载或构建FAISS索引
    # ========================
    if index_path.is_file() and documents_path.is_file():
        print("正在加载已有FAISS索引...")
        dense_retriever.load_index(str(index_dir))
    else:
        print("正在构建FAISS索引...")
        documents = load_directory(
            str(project_dir / "doc")
        )
        all_chunks = split_documents(
            documents,
            chunk_size=600,
            chunk_overlap=100
        )
        dense_retriever.build_index(all_chunks)
        dense_retriever.save_index(str(index_dir))

    # ========================
    # 3. 构建BM25索引
    # ========================
    print("正在构建BM25索引...")
    sparse_retriever = BM25Retriever()
    sparse_retriever.build_index(
        dense_retriever.documents
    )

    # ========================
    # 4. 初始化混合检索器
    # ========================
    hybrid_retriever = HybridRetriever(
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever
    )

    # ========================
    # 5. 初始化LLM
    # ========================
    llm = LLMClient()

    # ========================
    # 6. 初始化Reranker和RAG Pipeline
    # ========================
    reranker = LLMReranker(llm)

    # 创建带有检索器依赖的知识库工具
    search_knowledge = create_search_knowledge(
        hybrid_retriever,
        reranker
    )
    registry=ToolRegistry()
    registry.register(SEARCH_KNOWLEDGE_SCHEMA, search_knowledge)
    agent = AgentRuntime(llm=llm, registry=registry)


    agent.embedder = embedder
    return agent


def main():
    agent = create_agent()

    # ========================
    # 7. 用户问答循环
    # ========================
    while True:
        query = input("\n请输入问题：").strip()
        if query.lower() in ["exit", "quit"]:
            print("知识库已关闭")
            break
        if not query:
            continue
        try:
            answer=agent.run(query)
            print("\n===== AI回答 =====")
            print(answer)

        except Exception as e:
            print("问答失败：", e)


if __name__ == "__main__":

    main()