"""Filesystem locations used by training / evaluation scripts.

Everything is resolved from environment variables so the project runs from any
directory (no hard-coded machine paths):

* ``MY_BOT_RL_CKPT_DIR`` – where checkpoints, the replay buffer and
  ``training_report.json`` live. Overrides everything else.
* ``MY_BOT_RL_ROOT``     – repository root (exported by
  ``environment/activate.sh``). Checkpoints default to
  ``$MY_BOT_RL_ROOT/ros2_ws/src/my_bot_rl/checkpoints``.

If neither is set we fall back to ``~/.my_bot_rl/checkpoints``.
"""

import os


def _default_ckpt_dir() -> str:
    explicit = os.environ.get("MY_BOT_RL_CKPT_DIR")
    if explicit:
        return os.path.abspath(os.path.expanduser(explicit))
    root = os.environ.get("MY_BOT_RL_ROOT")
    if root:
        return os.path.join(os.path.abspath(os.path.expanduser(root)), "ros2_ws", "src", "my_bot_rl", "checkpoints")
    return os.path.join(os.path.expanduser("~"), ".my_bot_rl", "checkpoints")


CKPT_DIR = _default_ckpt_dir()
