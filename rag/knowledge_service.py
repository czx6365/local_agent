"""本地文件与索引管理；变更后由用户显式重建索引。"""
from pathlib import Path
from threading import RLock
import shutil
import tempfile

from data.loader import load_directory
from data.splitter import split_documents
from retrievers.faiss_retriever import FAISSRetriever
from retrievers.BM25_retriever import BM25Retriever
from retrievers.hybrid_retriever import HybridRetriever
from retrievers.rerank import LLMReranker
from agent.knowledge_tools import SEARCH_KNOWLEDGE_SCHEMA, create_search_knowledge
from agent.tool_registry import ToolRegistry
from agent.agent_runtime import AgentRuntime
from core.llm import LLMClient


class KnowledgeService:
    def __init__(self, agent, root=None):
        self.root = Path(root or Path(__file__).resolve().parent.parent)
        self.folder = self.root / 'doc'
        self.agent = agent
        self.lock = RLock()
        self.marker = self.root / "data/index_dirty"
        self.dirty = self.marker.exists()
        self.embedder = getattr(agent, "embedder", None)
        self.chunks = self._count_chunks()

    def _count_chunks(self):
        import json
        path = self.root / 'data/index/documents.json'
        return len(json.loads(path.read_text())) if path.exists() else 0

    def resolve(self, name):
        path = (self.folder / name).resolve()
        if not path.is_relative_to(self.folder.resolve()) or path.suffix.lower() not in {'.md', '.txt'} or path.name == 'README.md':
            raise ValueError('不支持的文件路径')
        return path

    def status(self):
        files = []
        for path in sorted(self.folder.rglob('*')):
            if path.is_file() and path.suffix in {'.md', '.txt'} and path.name != 'README.md':
                files.append({'path': path.relative_to(self.folder).as_posix(), 'size': path.stat().st_size})
        return {'files': files, 'chunks': self.chunks, 'dirty': self.dirty}

    def upload(self, name, content):
        if not name or '/' in name or '\\' in name:
            raise ValueError('文件名不合法')
        path = self.resolve('uploads/' + name)
        if path.exists():
            raise ValueError('文件已存在，请先删除或重命名')
        text = content.decode('utf-8-sig')
        if not text.strip():
            raise ValueError('文件不能为空')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')
        self.dirty = True
        self.marker.parent.mkdir(parents=True, exist_ok=True)
        self.marker.touch()

    def delete(self, name):
        path = self.resolve(name)
        if not path.is_file():
            raise FileNotFoundError(name)
        # 移到本地回收目录，保留原始资料。
        target = self.root / 'data/trash' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        import uuid
        shutil.move(str(path), str(target.with_name(uuid.uuid4().hex + '_' + target.name)))
        self.dirty = True
        self.marker.parent.mkdir(parents=True, exist_ok=True)
        self.marker.touch()

    def load(self):
        dense = FAISSRetriever(self.embedder)
        dense.load_index(str(self.root / "data/index"))
        self.agent = self._make_agent(dense, dense.documents)

    def _make_agent(self, dense, docs):
        sparse = BM25Retriever()
        sparse.build_index(docs)
        llm = LLMClient()
        registry = ToolRegistry()
        registry.register(SEARCH_KNOWLEDGE_SCHEMA, create_search_knowledge(HybridRetriever(dense, sparse), LLMReranker(llm)))
        return AgentRuntime(llm, registry)

    def rebuild(self):
        docs = split_documents(load_directory(str(self.folder)), 600, 100)
        if not docs:
            raise ValueError('知识库为空，请先上传文件')
        # 复用已加载的 embedding 模型，构建完成后才切换 Agent。
        from data.embedding import EmbeddingModel
        if self.embedder is None:
            self.embedder = EmbeddingModel()
        dense = FAISSRetriever(self.embedder)
        dense.build_index(docs)
        agent = self._make_agent(dense, docs)
        index_dir = self.root / 'data/index'
        index_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=index_dir.parent) as tmp:
            dense.save_index(tmp)
            index_dir.mkdir(exist_ok=True)
            for name in ['index.faiss', 'documents.json']:
                Path(tmp, name).replace(index_dir / name)
        self.agent = agent
        self.chunks = len(docs)
        self.marker.unlink(missing_ok=True)
        self.dirty = False


class KnowledgeManager:
    def __init__(self, default_agent, root=None):
        self.root = Path(root or Path(__file__).resolve().parent.parent)
        self.lock = RLock()
        self.services = {'default': KnowledgeService(default_agent, self.root)}
        self.embedder = getattr(default_agent, 'embedder', None)
        self.storage = self.root / 'data/knowledge_bases'
        self.storage.mkdir(parents=True, exist_ok=True)

    def list(self):
        import json
        entries = [{'id': 'default', 'name': '企业知识库'}]
        for path in sorted(self.storage.glob('*/metadata.json')):
            entries.append(json.loads(path.read_text(encoding='utf-8')))
        return entries

    def create(self, name):
        import json
        import uuid
        name = name.strip()
        if not name or len(name) > 60:
            raise ValueError('知识库名称须为 1～60 个字符')
        with self.lock:
            if any(item['name'] == name for item in self.list()):
                raise ValueError('知识库名称已存在')
            entry = {'id': uuid.uuid4().hex, 'name': name}
            folder = self.storage / entry['id']
            (folder / 'doc').mkdir(parents=True)
            (folder / 'metadata.json').write_text(json.dumps(entry, ensure_ascii=False), encoding='utf-8')
            return entry

    def get(self, identifier):
        with self.lock:
            if identifier in self.services:
                return self.services[identifier]
            if not any(item['id'] == identifier for item in self.list()):
                raise KeyError(identifier)
            service = KnowledgeService(None, self.storage / identifier)
            service.embedder = self.embedder
            if (service.root / 'data/index/index.faiss').exists():
                service.load()
            self.services[identifier] = service
            return service
