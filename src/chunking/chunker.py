from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer


def split_documents(docs, cfg):
    c = cfg["chunking"]
    tokenizer = AutoTokenizer.from_pretrained(c["tokenizer"])
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer=tokenizer,
        chunk_size=c["chunk_size"],
        chunk_overlap=c["chunk_overlap"],
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(docs)
