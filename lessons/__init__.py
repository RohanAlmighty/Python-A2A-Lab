"""
Lesson modules, one per A2A topic. Run them through ``main.py`` (see README).

To add a lesson, add its name and module path to ``LESSONS``. Modules are imported
only when they run, so importing this package does not load every lesson.
"""

LESSONS: dict[str, str] = {
    "hello_a2a": "lessons.hello_a2a",
    "streaming_a2a": "lessons.streaming_a2a",
    "multiturn_a2a": "lessons.multiturn_a2a",
    "routing_a2a": "lessons.routing_a2a",
    "orchestration_a2a": "lessons.orchestration_a2a",
    "cancel_resubscribe_a2a": "lessons.cancel_resubscribe_a2a",
}

DEFAULT_LESSON: str = "orchestration_a2a"
