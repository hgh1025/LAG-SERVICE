# LAG-Service — 설정 기반 RAG 챗봇

두 개의 RAG 서비스(FAQ CSV 챗봇, OTOPLUG PDF 문서 챗봇)를 **하나의 공유 파이프라인 + 서비스별 config**로 운영한다.
파이프라인 코드는 `src/`에 한 벌만 존재하고, 서비스 차이(로더·청크·컬렉션·LLM·프롬프트)는 `config/*.yaml`로만 분리된다.

## 구조

```
LAG-Service/
├─ config/
│  ├─ faq.yaml           # FAQ(csv) 서비스 설정
│  └─ otoplug.yaml       # OTOPLUG(pdf) 서비스 설정
├─ src/
│  ├─ config.py          # yaml 로더
│  ├─ ingestion/loader.py       # csv / pdf 문서 로드
│  ├─ chunking/chunker.py       # 토큰 기반 분할
│  ├─ embeddings/embedder.py    # BGE-m3 임베딩
│  ├─ vectordb/vector_store.py  # Chroma (비어있을 때만 인덱싱)
│  ├─ retrieval/retriever.py    # BM25+Chroma 앙상블 + Cross-Encoder 재정렬
│  ├─ prompts/prompt_templates.py
│  ├─ llm/llm_client.py         # ChatOpenAI
│  ├─ api/routes.py             # FastAPI 엔드포인트
│  ├─ utils/helpers.py          # format_docs, 로거
│  └─ pipeline.py               # 위 모듈을 config로 조립한 RAG 체인
├─ tests/test_app.py
├─ logs/
├─ main.py               # 실행 진입점 (--config, --mode)
├─ requirements.txt
└─ .env                  # API 키 (커밋 금지)
```

## 실행

```bash
# 의존성
pip install -r requirements.txt

# .env 준비
cp .env.example .env   # 값 채우기

# Gradio UI (기본)
python main.py --config config/faq.yaml
python main.py --config config/otoplug.yaml


uv run python main.py --config config/faq.yaml
uv run python main.py --config config/otoplug.yaml

# FastAPI 운영 서버 (:8000)
python main.py --config config/faq.yaml --mode api
```

FastAPI 엔드포인트:
- `GET /health`
- `POST /chat` — body: `{"question": "...", "chat_history": [{"role":"user","content":"..."}]}`

## 새 서비스 추가

`config/`에 yaml 하나만 추가하면 된다 (코드 수정 불필요).
최초 실행 시 벡터 DB가 비어있으면 자동 인덱싱하고, 이후에는 기존 컬렉션을 재사용한다.

## 데이터·벡터DB

- FAQ: `faq-bot/data/FAQ.csv` → `faq-bot/chroma_db` (최초 실행 시 생성)
- OTOPLUG: `pdf-qa/oto-plug/data/OTOPLUG_API_Guide.pdf` → `pdf-qa/oto-plug/chroma_db` (기존 인덱스 재사용)

기존 Jupyter 노트북(`faq-bot/FAQ_CSV.ipynb`, `pdf-qa/oto-plug/OTO_PDF.ipynb`)은 개발 기록으로 보존한다.
