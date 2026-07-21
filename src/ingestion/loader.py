from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders.csv_loader import CSVLoader


def load_documents(cfg):
    src = cfg["source"]
    if src["type"] == "csv":
        loader = CSVLoader(
            file_path=src["path"],
            metadata_columns=src.get("metadata_columns"),
            content_columns=src.get("content_columns"),
            encoding=src.get("encoding", "utf-8-sig"),
            csv_args={"delimiter": ",", "quotechar": '"'},
        )
    elif src["type"] == "pdf":
        loader = PyPDFLoader(src["path"])
    else:
        raise ValueError(f"Unknown source type: {src['type']}")
    return loader.load()
