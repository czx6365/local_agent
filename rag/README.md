# RAG 项目结构说明

## 目录划分

```
rag/
├── main.py              # 程序入口：构建索引 + 问答循环
├── core/                # 大模型客户端
│   └── llm.py           # LLMClient：封装 LLM 调用（generate / generate_with_tools）
├── data/                # 数据层
│   ├── document.py      # Document 数据模型（content + metadata）
│   ├── loader.py        # 文档加载：load_txt / load_directory
│   ├── splitter.py      # 文本切分：split_text / split_document(s)
│   ├── tokenizer.py     # 分词：jieba 分词 + 清洗
│   └── embedding.py     # 向量化：EmbeddingModel（bge-small-zh）
├── retrievers/          # 检索层
│   ├── retriever.py     # 检索基础：SearchResult、余弦相似度、向量检索
│   ├── BM25_retriever.py    # 稀疏检索：BM25（TF/DF/IDF 从零实现）
│   ├── faiss_retriever.py   # 稠密检索：FAISS 向量索引 + 持久化
│   ├── hybrid_retriever.py  # 混合检索：RRF 融合稠密+稀疏结果
│   └── rerank.py        # 重排序：LLM listwise 精排（含 CrossEncoder 版本）
├── pipeline/            # 管线层
│   └── rag_pipeline.py  # RAGPipeline：检索→重排→构建上下文→LLM 回答
├── agent/               # 工具调用与 Agent
│   ├── tool_registry.py # 工具注册表（jsonschema 校验）
│   ├── tools.py         # 具体工具定义（乘/加）
│   └── agent_runtime.py # AgentRuntime：Function Calling 循环
└── demos/               # 学习演示脚本
    ├── faiss_demo.py        # FAISS 最小可运行示例
    └── function_call_demo.py # Function Calling 单轮示例
```

## 数据流向

```
doc/ 文档 → loader(加载) → splitter(切块) → embedding(向量化)
    → faiss_retriever(稠密索引) + BM25_retriever(稀疏索引)
    → hybrid_retriever(RRF融合) → rerank(LLM重排) → llm(生成回答)
```

## 运行方式

**注意：所有命令都要在 `rag/` 目录下执行**（导入路径以 rag/ 为根）。

```bash
cd rag

# 主程序：企业知识库问答
python main.py

# 模块自测
python -m retrievers.BM25_retriever    # BM25 索引构建测试（读取 ../doc 下的文档）
python -m core.llm                     # LLM 客户端测试
python -m agent.agent_runtime          # Agent 问答循环

# 演示脚本（用 -m 运行，保证能找到 core/agent 等模块）
python -m demos.faiss_demo
python -m demos.function_call_demo
```

> 直接 `python demos/xxx.py` 运行会因脚本目录不在导入路径上而报 ModuleNotFoundError，
> 所以统一用 `python -m` 方式。
