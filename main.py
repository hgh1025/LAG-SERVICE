import argparse

from langchain_core.messages import AIMessage, HumanMessage

from src.pipeline import RAGPipeline


def run_ui(pipeline):
    # pyrefly: ignore [missing-import]
    import gradio as gr

    def streaming_bot(message, history):
        chat_history = []
        for item in history:
            if isinstance(item, dict):
                if item.get("role") == "user":
                    chat_history.append(HumanMessage(content=item["content"]))
                elif item.get("role") == "assistant":
                    chat_history.append(AIMessage(content=item["content"]))
        try:
            partial = ""
            for chunk in pipeline.stream(message, chat_history):
                partial += chunk
                yield partial
        except Exception as e:
            yield f"오류가 발생했습니다: {e}"

    demo = gr.ChatInterface(
        fn=streaming_bot,
        title=pipeline.cfg["ui"]["title"],
        description=pipeline.cfg["ui"]["description"],
        analytics_enabled=False,
    )
    demo.launch()


def run_api(config_path):
    import uvicorn

    from src.api.routes import create_app

    uvicorn.run(create_app(config_path), host="0.0.0.0", port=8000)


def main():
    parser = argparse.ArgumentParser(description="설정 기반 RAG 챗봇 서비스")
    parser.add_argument("--config", required=True, help="서비스 config 경로 (예: config/faq.yaml)")
    parser.add_argument("--mode", choices=["ui", "api"], default="ui", help="ui: Gradio, api: FastAPI")
    args = parser.parse_args()

    if args.mode == "api":
        run_api(args.config)
    else:
        run_ui(RAGPipeline(args.config))


if __name__ == "__main__":
    main()
