"""Check the Python environment and configuration before doing any work."""

import importlib
import logging
import sys

from triage.config import load_config
from triage.logging_utils import setup_logging

PACKAGES = ["numpy", "pandas", "sklearn", "matplotlib", "yaml"]
logger = logging.getLogger("check_env")


def main() -> None:
    """Log versions; exit with an error if a package is missing."""
    config = load_config()
    setup_logging(config.paths["logs_dir"])
    logger.info("Python %s", sys.version.split()[0])
    failed = False
    for name in PACKAGES:
        try:
            logger.info("%s %s", name, importlib.import_module(name).__version__)
        except ImportError as error:
            logger.error("%s cannot be imported: %s", name, error)
            failed = True
    try:  # needed only for the transformer and LLM steps
        import torch
        import transformers

        logger.info(
            "torch %s, transformers %s, GPU available: %s",
            torch.__version__,
            transformers.__version__,
            torch.cuda.is_available(),
        )
    except ImportError:
        logger.warning("torch or transformers not installed; the neural steps will not run")
    if failed:
        raise SystemExit("Environment check FAILED")
    logger.info("Environment check PASSED")


if __name__ == "__main__":
    main()
