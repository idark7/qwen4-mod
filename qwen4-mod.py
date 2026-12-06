"""The old name of qwenup.py, kept so shortcuts and commands from before the rename keep working."""
import pathlib
import runpy
import sys

sys.argv[0] = str(pathlib.Path(__file__).with_name('qwenup.py'))
runpy.run_path(sys.argv[0], run_name='__main__')
