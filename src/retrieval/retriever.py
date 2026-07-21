from kiwipiepy import Kiwi
from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain_classic.retrievers.document_compressors import (
    CrossEncoderReranker,
    DocumentCompressorPipeline,
)
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.document_transformers import EmbeddingsRedundantFilter
from langchain_community.retrievers import BM25Retriever


def _kiwi_tokenize(text, kiwi):
    return [t.form for t in kiwi.tokenize(text)]


def build_retriever(cfg, vector_store, chunks, embeddings):
    r = cfg["retrieval"]

    # Dense(Chroma) + Sparse(BM25, 한국어 Kiwi 토크나이저) 앙상블
    dense = vector_store.as_retriever(search_kwargs={"k": r["k"]})
    kiwi = Kiwi()
    bm25 = BM25Retriever.from_documents(
        documents=chunks,
        preprocess_func=lambda x: _kiwi_tokenize(x, kiwi),
    )
    ensemble = EnsembleRetriever(retrievers=[dense, bm25], weights=r["weights"])

    # 중복 제거 -> Cross-Encoder 재정렬 파이프라인
    reranker_model = HuggingFaceCrossEncoder(model_name=r["reranker_model"])
    reranker = CrossEncoderReranker(model=reranker_model, top_n=r["top_n"])
    redundant_filter = EmbeddingsRedundantFilter(embeddings=embeddings)
    compressor = DocumentCompressorPipeline(transformers=[redundant_filter, reranker])

    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=ensemble,
    )
