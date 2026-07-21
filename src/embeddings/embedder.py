from langchain_huggingface import HuggingFaceEmbeddings


def build_embeddings(cfg):
    return HuggingFaceEmbeddings(model_name=cfg["embedding"]["model"])
