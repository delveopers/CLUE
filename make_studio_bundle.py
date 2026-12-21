"""
  compiles all the code files into a zip
"""

import sys
import zipfile
from pathlib import Path

CODE = [
  'engine/chess/board.py', 'engine/chess/fen.py', 'engine/chess/move.py', 'engine/chess/move_generator.py',
  'engine/chess/pgn.py', 'engine/chess/rules.py', 'engine/chess/state.py', 'engine/chess/zobrist.py',
  'engine/encoding/move_encoder.py', 'engine/encoding/position_encoder.py', 'engine/nn/model.py',
  'trainer/build_shards.py', 'trainer/dataset.py', 'trainer/train.py',
]
TESTS = [
  'tests/conftest.py', 'tests/test_fen.py', 'tests/test_hashing.py', 'tests/test_make_unmake.py', 'tests/test_model.py',
  'tests/test_move_encoding.py', 'tests/test_moves.py', 'tests/test_pgn.py', 'tests/test_position_encoding.py',
  'tests/test_rules.py', 'tests/test_dataset.py', 'tests/test_build_shards.py', 'tests/test_train.py',
]
PACKAGES = ['engine', 'engine/chess', 'engine/encoding', 'engine/nn', 'trainer']
REQUIREMENTS = 'numpy\ntorch\nzstandard\npytest\n'
TOP = 'chess-engine'

def main():
  root = Path(__file__).resolve().parent
  missing_code = [f for f in CODE if not (root / f).is_file()]
  if missing_code:
    sys.exit('missing required files:\n  ' + '\n  '.join(missing_code))
  tests = [f for f in TESTS if (root / f).is_file()]
  if len(tests) < len(TESTS):
    print('warning, tests not found (left out):', ', '.join(sorted(set(TESTS) - set(tests))))

  out = root / 'dist' / f'{TOP}.zip'
  out.parent.mkdir(exist_ok=True)
  with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as bundle:
    for f in CODE + tests:
      bundle.write(root / f, f'{TOP}/{f}')
    for package in PACKAGES:
      bundle.writestr(f'{TOP}/{package}/__init__.py', '')
    bundle.writestr(f'{TOP}/requirements.txt', REQUIREMENTS)
  print(f'wrote {out} ({out.stat().st_size / 1024:.0f} KiB): {len(CODE)} code files, {len(tests)} test files')

if __name__ == '__main__':
  main()