import importlib
from pathlib import Path

def test_computational_modules_import():
    for p in (Path(__file__).resolve().parents[1]/'scripts').glob('*.py'):
        importlib.import_module(p.stem)

def test_no_plotting_dependencies():
    import ast
    root=Path(__file__).resolve().parents[1]
    for p in (root/'scripts').glob('*.py'):
        tree=ast.parse(p.read_text(encoding='utf-8-sig'))
        for n in ast.walk(tree):
            if isinstance(n,ast.Import):assert all(not a.name.startswith('matplotlib') for a in n.names)
            if isinstance(n,ast.ImportFrom):assert not (n.module or '').startswith('matplotlib')
