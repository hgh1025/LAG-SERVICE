from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


def build_prompt(cfg):
    return ChatPromptTemplate.from_messages([
        ("system", cfg["prompt"]["system"]),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ])
