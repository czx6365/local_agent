# TF: term frequency 词频，单词在单篇文档内出现次数
# DF: document frequency 文档频率，包含该单词的文档总数量
# IDF: Inverse Document Frequency 逆文档频率，衡量单词区分度
# TF-IDF 算法基础
# BM25 在TF-IDF基础上引入 Document Length Normalization（文档长度归一化），削弱长文档天然占优的问题
from collections import Counter
import math
from retrievers.retriever import SearchResult

def calculate_tf(tokens: list[str]) -> Counter:
    """计算单篇文档的词频TF，返回Counter: {单词:出现次数}"""
    return Counter(tokens)


def calculate_df(tokenized_documents: list[list[str]]) -> Counter:
    """计算全局DF：统计每个词出现在多少篇不同文档里"""
    df_counter = Counter()
    for doc in tokenized_documents:
        unique_word = set(doc)  # 一篇文档里同一个词只计数一次
        for word in unique_word:
            df_counter[word] += 1
    return df_counter


def calculate_idf(
    df_counter: Counter,
    N: int
) -> dict[str, float]:
    """
    BM25专用IDF（Robertson平滑版本，和标准TF-IDF的ln(N/df)不一样）
    :param df_counter: DF统计结果
    :param N: 全部文档总数
    """
    idf = {}
    for word, df in df_counter.items():
        numerator = N - df + 0.5
        denominator = df + 0.5
        idf_val = math.log(1 + numerator / denominator)
        idf[word] = idf_val
    return idf


def calculate_doc_lengths(
    tokenized_documents: list[list[str]]
) -> list[int]:
    """批量计算每一篇文档的长度（token数量），返回长度列表"""
    doc_lengths = []
    for doc in tokenized_documents:
        length = len(doc)
        doc_lengths.append(length)
    return doc_lengths


def calculate_avgdl(
    doc_lengths: list[int]
) -> float:
    """average document length：全部文档的平均长度，BM25归一化核心参数"""
    if not doc_lengths:
        raise ValueError("文档长度列表不能为空")
    total = 0
    for i in doc_lengths:
        total += i
    return total / len(doc_lengths)


def calculate_bm25_score(
    query_tokens: list[str],
    doc_tf: Counter,
    idf: dict[str, float],
    doc_length: int,
    avgdl: float,
    k1: float = 1.5,
    b: float = 0.75
) -> float:
    """
    计算【单篇文档】相对于查询query的BM25相关性分数
    :param query_tokens: 用户查询分词后的token列表
    :param doc_tf: 当前待打分文档的TF
    :param idf: 全局预计算好的idf字典
    :param doc_length: 当前文档token长度
    :param avgdl: 全局文档平均长度
    :param k1: 词频饱和调节系数，控制TF增长上限，默认1.5
    :param b: 长度归一化系数，0=不做长度归一，1=完全归一，默认0.75
    """
    # 校验：平均文档长度不能为0
    if avgdl <= 0:
        raise ValueError("avgdl要大于0")

    # 初始化总分
    score = 0.0

    # 遍历查询里每一个关键词，逐词累加得分
    for query_t in query_tokens:
        # 获取该词在当前文档的词频
        tff = doc_tf[query_t]
        # 当前文档不含这个词，直接跳过，贡献0分
        if tff == 0:
            continue
        # 取出该词的idf，未登录词默认idf=0，不贡献分数
        idff = idf.get(query_t, 0.0)

        # BM25单词得分公式：idf * [ tf*(k1+1) / ( tf + k1*(1-b + b*doc_len/avgdl) ) ]
        numerator = tff * (k1 + 1)
        denominator = tff + k1 * (1 - b + b * doc_length / avgdl)

        # 累加该词的相关性分数
        score += idff * numerator / denominator

    return score

from data.document import Document
from data.tokenizer import tokenize,tokenize_documents
class BM25Retriever:
    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75
    ):

        self.documents = []
        self.tf_list = []
        self.idf = {}
        self.doc_lengths = []
        self.avgdl = 0.0

        self.k1 = k1
        self.b = b

    def build_index(self,documents:list[Document]):
        if not documents:
            raise ValueError("documents不能为空") 
        self.documents=documents.copy()
        tokenized_documents=tokenize_documents(documents)
        self.tf_list=[]
        for tokens in tokenized_documents:
            tf=calculate_tf(tokens)
            self.tf_list.append(tf)
        df=calculate_df(tokenized_documents)
        self.idf=calculate_idf(df,len(documents))
        self.doc_lengths=calculate_doc_lengths(tokenized_documents)
        self.avgdl=calculate_avgdl(self.doc_lengths)
        if self.avgdl <= 0:
         raise ValueError("平均文档长度必须大于0")

    def search(
    self,
    query: str,
    top_k: int = 3
) -> list[SearchResult]:

        # 检查索引是否已经建立
        if not self.documents or self.avgdl <= 0:
            raise ValueError("请先建立BM25索引")

        if top_k <= 0:
            raise ValueError("top_k必须大于0")

        # 用户问题分词
        query_tokens = tokenize(query)

        results = []

        # 遍历所有文档
        for idx, document in enumerate(self.documents):

            # 计算当前文档的BM25分数
            score = calculate_bm25_score(
                query_tokens=query_tokens,
                doc_tf=self.tf_list[idx],
                idf=self.idf,
                doc_length=self.doc_lengths[idx],
                avgdl=self.avgdl,
                k1=self.k1,
                b=self.b
            )

            # 过滤没有关键词匹配的文档
            if score <= 0:
                continue

            # 封装检索结果
            result = SearchResult(
                document=document,
                score=score
            )

            results.append(result)

        # 按照BM25分数降序排序
        results = sorted(
            results,
            key=lambda result: result.score,
            reverse=True
        )

        return results[:top_k]


if __name__=="__main__":
    # 自测：在 rag/ 目录下运行 python -m retrievers.BM25_retriever
    from data.loader import load_directory
    from data.splitter import split_documents
    documents=load_directory("../doc")
    all_chunks=split_documents(documents,chunk_size=50,chunk_overlap=10)
    retriever=BM25Retriever()
    retriever.build_index(all_chunks)

     # 输出统计结果
    print("文档数量：", len(retriever.documents))
    print("TF数量：", len(retriever.tf_list))
    print("词表大小：", len(retriever.idf))
    print("文档长度：", retriever.doc_lengths)
    print("平均文档长度：", retriever.avgdl)

    print("\n第一篇文档：")
    print(retriever.documents[0].content)

    print("\n第一篇文档TF：")
    print(retriever.tf_list[0])

    # 检查数据数量
    assert len(retriever.documents) == len(all_chunks)
    assert len(retriever.tf_list) == len(all_chunks)
    assert len(retriever.doc_lengths) == len(all_chunks)
    assert retriever.avgdl > 0

    # 检查每篇文档的词频总数是否等于文档长度
    for tf, length in zip(
        retriever.tf_list,
        retriever.doc_lengths
    ):
        assert sum(tf.values()) == length

    print("\nBM25 索引构建测试通过！")