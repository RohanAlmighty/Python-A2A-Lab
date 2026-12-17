"""
Entry point for running any lesson (defaults to the latest lesson).
"""

import argparse
import importlib
import sys

from lessons import DEFAULT_LESSON, LESSONS


def main() -> None:
    """Parse the optional ``--lesson`` flag and run the selected lesson.

    :return: None.
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--lesson",
        choices=LESSONS,
        default=DEFAULT_LESSON,
        help=f"Lesson to run (default: {DEFAULT_LESSON}).",
    )
    args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]

    lesson = importlib.import_module(LESSONS[args.lesson])
    lesson.main()


if __name__ == "__main__":
    main()
