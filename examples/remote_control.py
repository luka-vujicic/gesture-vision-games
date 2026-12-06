"""
Talk to a running engine from another terminal or notebook.

The engine writes its live state to engine_state.json (every 0.25 s) and picks up
one command at a time from engine_command.json, both in the folder it was started from.

    python examples/remote_control.py state
    python examples/remote_control.py mode 4
    python examples/remote_control.py banner "Hello from another script"
    python examples/remote_control.py game bubble
    python examples/remote_control.py quit
"""

import json
import sys
from pathlib import Path

STATE = Path("engine_state.json")
COMMAND = Path("engine_command.json")
GAMES = {"bubble": "GAME_BUBBLE", "star": "GAME_STAR", "menu": "MENU", "camera": "CAMERA"}


def read_state():
    if not STATE.exists():
        return {"status": "no state yet - is the engine running in this folder?"}
    return json.loads(STATE.read_text(encoding="utf-8"))


def send(action, **kwargs):
    COMMAND.write_text(json.dumps({"action": action, **kwargs}), encoding="utf-8")


def main(argv):
    if not argv or argv[0] == "state":
        print(json.dumps(read_state(), indent=2))
    elif argv[0] == "mode":
        send("set_mode", mode=int(argv[1]))
    elif argv[0] == "game":
        send("set_state", state=GAMES[argv[1]])
    elif argv[0] == "banner":
        send("banner", text=" ".join(argv[1:]), duration=5.0)
    elif argv[0] == "quit":
        send("quit")
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
