from langchain_chroma import Chroma


def build_vector_store(cfg, embeddings, chunks=None):
    v = cfg["vectordb"]
    db = Chroma(
        collection_name=v["collection_name"],
        embedding_function=embeddings,
        persist_directory=v["persist_directory"],
    )
    # 컬렉션이 비어있을 때만 새로 인덱싱 (재실행 시 임베딩 재계산 방지)
    if db._collection.count() == 0:
        if not chunks:
            raise ValueError("벡터 저장소가 비어있고 인덱싱할 chunks가 없습니다.")
        ids = [f"DOC_{i}" for i in range(1, len(chunks) + 1)]
        db = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=v["collection_name"],
            persist_directory=v["persist_directory"],
            collection_metadata={"hnsw:space": "cosine"},
            ids=ids,
        )
    return db
