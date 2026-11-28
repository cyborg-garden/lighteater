"""What the packaged `lighteater-cli` runs: the `lighteater` command, with a
console, beside the app. `dtouch.cli.entry` calls `freeze_support` first."""
from dtouch.cli import entry

if __name__ == "__main__":
    entry()
