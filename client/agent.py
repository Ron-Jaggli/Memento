"""Backwards-compatible entry point. Use the `memento` command instead:

    memento --ollama qwen3:8b "your question"
    memento --providers
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memento.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
