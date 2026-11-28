"""What the packaged `LightEater` app runs (the one a person double-clicks).

`freeze_support` comes first, before anything heavy is imported: Circuit
Bender bends in a worker that is this same program started again, and that
second copy has to become the worker here instead of opening the app.
"""
import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from dtouch.app import entry
    entry()
