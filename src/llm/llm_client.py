from langchain_openai import ChatOpenAI


def build_llm(cfg):
    l = cfg["llm"]
    return ChatOpenAI(model=l["model"], temperature=l["temperature"], top_p=l["top_p"])
