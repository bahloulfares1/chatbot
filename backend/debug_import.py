import importlib, traceback

try:
    importlib.import_module('app')
    print('import succeeded')
except Exception:
    traceback.print_exc()
    raise
