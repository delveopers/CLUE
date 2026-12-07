import re
import sys
import zipfile
import pytest
from engine.chess.pgn import iter_games, load_pgn_file, PGNError
from trainer import build_shards
from trainer.dataset import make_header_filter, filter_games, ends_in_checkmate

MATE = '[Event "{n}"]\n[Result "0-1"]\n[WhiteElo "2500"]\n[BlackElo "2450"]\n[TimeControl "{tc}"]\n\n1. f3 e5 2. g4 Qh4# 0-1\n'
RESIGN = '[Event "{n}"]\n[Result "1-0"]\n[WhiteElo "2500"]\n[BlackElo "2450"]\n[TimeControl "{tc}"]\n\n1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 1-0\n'
BROKEN = '[Event "broken"]\n[Result "1-0"]\n[WhiteElo "1000"]\n[BlackElo "1000"]\n[TimeControl "60+0"]\n\n1. e4 e5 2. Qxh7 1-0\n'

def corpus(count=20, tc='300+0', prefix='g'):
  return '\n'.join((MATE if i % 2 == 0 else RESIGN).format(n=f'{prefix}{i}', tc=tc) for i in range(count))

def titles(games):
  return [g.headers['Event'] for g in games]

def test_zip_archive_is_read_directly(tmp_path):
  path = tmp_path / 'lichess_elite_2023-01.zip'
  with zipfile.ZipFile(path, 'w') as archive:
    archive.writestr('lichess_elite_2023-01.pgn', corpus(6))
  assert titles(load_pgn_file(path)) == [f'g{i}' for i in range(6)]

def test_zip_with_several_pgn_members_is_read_in_order_and_ignores_other_files(tmp_path):
  path = tmp_path / 'multi.zip'
  with zipfile.ZipFile(path, 'w') as archive:
    archive.writestr('b.pgn', MATE.format(n='second', tc='300+0'))
    archive.writestr('a.pgn', MATE.format(n='first', tc='300+0'))
    archive.writestr('readme.txt', 'not a game')
  assert titles(load_pgn_file(path)) == ['first', 'second']

def test_zst_archive_is_read_directly(tmp_path):
  zstandard = pytest.importorskip('zstandard')
  path = tmp_path / 'games.pgn.zst'
  path.write_bytes(zstandard.ZstdCompressor().compress(corpus(6).encode('utf-8')))
  assert titles(load_pgn_file(path)) == [f'g{i}' for i in range(6)]

def test_plain_and_compressed_files_give_identical_games(tmp_path):
  plain = tmp_path / 'games.pgn'
  plain.write_text(corpus(8), encoding='utf-8')
  archive = tmp_path / 'games.zip'
  with zipfile.ZipFile(archive, 'w') as z:
    z.writestr('games.pgn', corpus(8))
  assert [g.moves for g in load_pgn_file(plain)] == [g.moves for g in load_pgn_file(archive)]

def test_header_filter_runs_before_move_resolution():
  text = BROKEN + '\n' + MATE.format(n='ok', tc='300+0')
  assert titles(iter_games(text, skip_invalid=False, header_filter=make_header_filter(min_elo=2000))) == ['ok']
  with pytest.raises(PGNError):
    list(iter_games(text, skip_invalid=False))

def test_sampling_is_seeded_and_close_to_the_requested_fraction():
  headers = [{'Event': str(i)} for i in range(4000)]
  def picks(seed):
    accept = make_header_filter(sample_fraction=0.25, seed=seed)
    return [h['Event'] for h in headers if accept(h)]
  first, again, other = picks(0), picks(0), picks(1)
  assert first == again and first != other
  assert 0.2 < len(first) / 4000 < 0.3

def test_only_checkmates_keeps_mates_and_drops_resignations():
  games = list(iter_games(corpus(6)))
  assert [ends_in_checkmate(g) for g in games] == [True, False, True, False, True, False]
  assert titles(filter_games(games, only_checkmates=True)) == ['g0', 'g2', 'g4']

def test_min_plies_drops_short_games():
  games = list(iter_games(corpus(4)))
  assert titles(filter_games(games, min_plies=5)) == ['g1', 'g3']

def run_cli(monkeypatch, capsys, *args):
  monkeypatch.setattr(sys, 'argv', ['build_shards', *map(str, args)])
  build_shards.main()
  return capsys.readouterr().out

def test_cli_expands_wildcards_and_reads_archives(tmp_path, monkeypatch, capsys):
  for month in ('01', '02'):
    with zipfile.ZipFile(tmp_path / f'lichess_elite_2023-{month}.zip', 'w') as z:
      z.writestr(f'lichess_elite_2023-{month}.pgn', corpus(8))
  out = run_cli(monkeypatch, capsys, tmp_path / 'lichess_elite_2023-*.zip', '--out', tmp_path / 'shards', '--val-fraction', 0.25, '--shard-size', 16)
  assert 'train: 12 games' in out and 'val: 4 games' in out

def test_cli_filters_samples_and_limits(tmp_path, monkeypatch, capsys):
  pgn = tmp_path / 'g.pgn'
  pgn.write_text(corpus(10, '60+0') + '\n' + corpus(20, '300+0', prefix='h'), encoding='utf-8')
  out = run_cli(monkeypatch, capsys, pgn, '--out', tmp_path / 'a', '--min-seconds', 300, '--val-fraction', 0.25, '--shard-size', 16)
  assert 'train: 15 games' in out and 'val: 5 games' in out
  out = run_cli(monkeypatch, capsys, pgn, '--out', tmp_path / 'b', '--min-seconds', 300, '--only-checkmates', '--val-fraction', 0.25, '--shard-size', 16)
  assert 'train: 8 games' in out and 'val: 2 games' in out
  out = run_cli(monkeypatch, capsys, pgn, '--out', tmp_path / 'c', '--min-seconds', 300, '--max-games', 4, '--val-fraction', 0.25, '--shard-size', 16)
  assert 'train: 3 games' in out and 'val: 1 games' in out
  out = run_cli(monkeypatch, capsys, pgn, '--out', tmp_path / 'd', '--min-seconds', 300, '--sample-fraction', 0.5, '--val-fraction', 0.25, '--shard-size', 16)
  assert 5 <= sum(int(n) for n in re.findall(r'(\d+) games,', out)) <= 15