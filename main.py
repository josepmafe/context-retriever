import logging

logger = logging.getLogger(__name__)


def run_gui_app():
    import importlib
    import pathlib
    import subprocess

    try:
        importlib.import_module("streamlit")
    except ImportError:
        raise ImportError("GUI dependencies not found. Install them running `uv sync --group gui`")

    logger.info("Launching Context retriever GUI...")

    ui_script = pathlib.Path(__file__).parent / "src" / "ui" / "Context_retriever.py"
    subprocess.run(["streamlit", "run", str(ui_script)])


def run_cli_app(**kwargs):
    from context_retriever.rag.cli import main

    logger.info("Running Context retriever from CLI")
    main(**kwargs)


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(description="Run the Context retriever app")
    parser.add_argument("--disable-gui", action="store_true", help="Run the program without the GUI")
    parser.add_argument(
        "-f",
        "--file-name",
        required=False,
        type=str,
        help="The file whose content will be added to the Vector store. Only used if ``--disable-gui`` is set",
    )
    parser.add_argument(
        "-q",
        "--query",
        required=False,
        type=str,
        help="The query used to retrieve similar chunks from the vector store. Only used if ``--disable-gui`` is set",
    )
    parser.add_argument(
        "--enable-multi-query",
        action="store_true",
        help=(
            "Generate alternative queries to the given one and retrieve chunks relevants to all of them. "
            "Only used if ``--disable-gui`` is set"
        ),
    )
    parser.add_argument(
        "--enable-reranking",
        action="store_true",
        help=(
            "Re-rank the retrieved chunks before returning the most relevant ones. "
            "Only used if ``--disable-gui`` is set"
        ),
    )

    args = parser.parse_args()

    if args.disable_gui:
        run_cli_app(
            file_name=args.file_name,
            query=args.query,
            enable_multi_query=args.enable_multi_query,
            enable_reranking=args.enable_reranking,
        )
    else:
        run_gui_app()
