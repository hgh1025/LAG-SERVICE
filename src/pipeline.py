from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langfuse.langchain import CallbackHandler

from src.chunking.chunker import split_documents
from src.config import load_config
from src.embeddings.embedder import build_embeddings
from src.ingestion.loader import load_documents
from src.llm.llm_client import build_llm
from src.prompts.prompt_templates import build_prompt
from src.retrieval.retriever import build_retriever
from src.utils.helpers import format_docs, get_logger
from src.vectordb.vector_store import build_vector_store

load_dotenv()


class RAGPipeline:
    """설정(config) 기반 RAG 파이프라인. 서비스별 yaml 하나로 전체 체인을 구성한다."""

    def __init__(self, config_path):
        self.cfg = load_config(config_path)
        self.log = get_logger(self.cfg["service"]["name"])
        self.langfuse = CallbackHandler()
        self._build()

    def _build(self):
        docs = load_documents(self.cfg)
        chunks = split_documents(docs, self.cfg)
        self.log.info("문서 %d개 -> 청크 %d개", len(docs), len(chunks))

        embeddings = build_embeddings(self.cfg)
        vector_store = build_vector_store(self.cfg, embeddings, chunks)
        retriever = build_retriever(self.cfg, vector_store, chunks, embeddings)
        prompt = build_prompt(self.cfg)
        llm = build_llm(self.cfg)

        # retriever -> prompt -> LLM -> parser
        self.chain = (
            {
                "context": (lambda x: x["question"]) | retriever | format_docs,
                "question": lambda x: x["question"],
                "chat_history": lambda x: x["chat_history"],
            }
            | prompt
            | llm
            | StrOutputParser()
        )
        self.log.info("파이프라인 준비 완료: %s", self.cfg["service"]["name"])

    def stream(self, question, chat_history=None):
        return self.chain.stream(
            {"question": question, "chat_history": chat_history or []},
            config={"callbacks": [self.langfuse]},
        )

    def invoke(self, question, chat_history=None):
        return self.chain.invoke(
            {"question": question, "chat_history": chat_history or []},
            config={"callbacks": [self.langfuse]},
        )
