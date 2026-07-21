"""기본 스모크 테스트: config 로딩과 로더 분기.

전체 파이프라인 테스트는 임베딩 모델 다운로드가 필요하므로 별도 통합 테스트로 분리.
실행: pytest tests/
"""
from src.config import load_config


def test_load_faq_config():
    cfg = load_config("config/faq.yaml")
    assert cfg["source"]["type"] == "csv"
    assert cfg["vectordb"]["collection_name"] == "faq_collection"
    assert "{context}" in cfg["prompt"]["system"]


def test_load_otoplug_config():
    cfg = load_config("config/otoplug.yaml")
    assert cfg["source"]["type"] == "pdf"
    assert cfg["vectordb"]["collection_name"] == "otoplug_collection"


def test_loader_rejects_unknown_type():
    import pytest

    from src.ingestion.loader import load_documents

    with pytest.raises(ValueError):
        load_documents({"source": {"type": "xml", "path": "x"}})
