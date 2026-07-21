import logging
from pathlib import Path


def format_docs(docs):
    return "\n\n".join(
        f"[페이지 {doc.metadata.get('page', '?')}] {doc.page_content}"
        for doc in docs
    )


def get_logger(name="rag", log_file="logs/app.log"):
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    for handler in (logging.FileHandler(log_file, encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger
