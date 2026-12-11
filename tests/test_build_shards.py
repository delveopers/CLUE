import re
import sys
import zipfile
import pytest
import logging
import json
from engine.chess.pgn import iter_games, load_pgn_file, is_readable_archive, PGNError
from trainer import build_shards
from trainer.dataset import make_header_filter, filter_games, ends_in_checkmate, build_split_dataset, rebuild_manifest, ShardDataset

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


def bogus_zip(path):
  path.write_text('<html><body>404 Not Found</body></html>')
  return path

def good_zip(path, count=8, prefix='g'):
  with zipfile.ZipFile(path, 'w') as z:
    z.writestr(path.stem + '.pgn', corpus(count, prefix=prefix))
  return path

def test_is_readable_archive(tmp_path):
  zstandard = pytest.importorskip('zstandard')
  plain = tmp_path / 'a.pgn'
  plain.write_text(corpus(2))
  empty = tmp_path / 'empty.pgn'
  empty.write_text('')
  fake_zst = tmp_path / 'fake.pgn.zst'
  fake_zst.write_text('not zstd')
  real_zst = tmp_path / 'real.pgn.zst'
  real_zst.write_bytes(zstandard.ZstdCompressor().compress(b'abc'))
  assert is_readable_archive(good_zip(tmp_path / 'ok.zip'))
  assert is_readable_archive(plain) and is_readable_archive(real_zst)
  assert not is_readable_archive(bogus_zip(tmp_path / 'bad.zip'))
  assert not is_readable_archive(fake_zst) and not is_readable_archive(empty) and not is_readable_archive(tmp_path / 'missing.zip')

def test_truncated_zip_is_detected_up_front(tmp_path):
  full = good_zip(tmp_path / 'full.zip', count=200)
  cut = tmp_path / 'cut.zip'
  cut.write_bytes(full.read_bytes()[: full.stat().st_size // 2])
  assert not is_readable_archive(cut)

def test_loader_skips_a_corrupt_archive_logs_it_and_strict_mode_raises(tmp_path, caplog):
  bad = bogus_zip(tmp_path / 'bad.zip')
  with caplog.at_level(logging.ERROR):
    assert list(load_pgn_file(bad)) == []
  assert 'bad.zip' in caplog.text and 'BadZipFile' in caplog.text
  with pytest.raises(zipfile.BadZipFile):
    list(load_pgn_file(bad, skip_invalid=False))

def test_loader_still_raises_for_a_path_that_does_not_exist(tmp_path):
  with pytest.raises(FileNotFoundError):
    list(load_pgn_file(tmp_path / 'nope.pgn'))

def test_truncated_zst_keeps_the_games_before_the_cut(tmp_path):
  zstandard = pytest.importorskip('zstandard')
  data = zstandard.ZstdCompressor(level=1).compress(corpus(3000).encode('utf-8'))
  path = tmp_path / 'cut.pgn.zst'
  path.write_bytes(data[: int(len(data) * 0.7)])
  games = list(load_pgn_file(path))
  assert 0 < len(games) < 3000

def test_cli_skips_an_unreadable_file_in_the_middle_and_finishes(tmp_path, monkeypatch, capsys):
  dl = tmp_path / 'dl'
  dl.mkdir()
  good_zip(dl / 'lichess_elite_2023-01.zip', 8, 'a')
  bogus_zip(dl / 'lichess_elite_2023-02.zip')
  good_zip(dl / 'lichess_elite_2023-03.zip', 8, 'c')
  out = run_cli(monkeypatch, capsys, dl / 'lichess_elite_*.zip', '--out', tmp_path / 'shards', '--val-fraction', 0.25, '--shard-size', 16)
  assert 'WARNING: skipping unreadable input files' in out and 'lichess_elite_2023-02.zip' in out
  assert 'train: 12 games' in out and 'val: 4 games' in out
  assert (tmp_path / 'shards' / 'train' / 'manifest.json').exists()

def test_cli_exits_clearly_when_no_input_is_readable(tmp_path, monkeypatch, capsys):
  bad = bogus_zip(tmp_path / 'bad.zip')
  monkeypatch.setattr(sys, 'argv', ['build_shards', str(bad), '--out', str(tmp_path / 'shards')])
  with pytest.raises(SystemExit) as info:
    build_shards.main()
  assert 'no readable input files' in str(info.value)

@pytest.mark.parametrize('failure', [RuntimeError, KeyboardInterrupt])
def test_build_finalises_what_was_written_when_the_input_stream_fails(tmp_path, failure):
  games = list(iter_games(corpus(20)))
  def stream():
    yield from games[:13]
    raise failure('input died')
  with pytest.raises(failure):
    build_split_dataset(stream(), tmp_path, val_fraction=0.25, shard_size=16)
  total = sum(len(ShardDataset(tmp_path / name)) for name in ('train', 'val'))
  assert total == sum(len(g.moves) for g in games[:13])

def test_repair_rebuilds_manifests_for_a_crashed_build(tmp_path, monkeypatch, capsys):
  original = build_split_dataset(iter_games(corpus(40)), tmp_path, val_fraction=0.25, shard_size=16)
  for name in ('train', 'val'):
    (tmp_path / name / 'manifest.json').unlink()
  out = run_cli(monkeypatch, capsys, '--repair', tmp_path / 'train', tmp_path / 'val')
  for name in ('train', 'val'):
    rebuilt = json.loads((tmp_path / name / 'manifest.json').read_text())
    assert rebuilt['num_positions'] == original[name]['num_positions'] and rebuilt['recovered'] is True
    assert len(ShardDataset(tmp_path / name)) == original[name]['num_positions']
  assert f'{original["train"]["num_positions"]} positions' in out

def test_repair_refuses_a_folder_without_shards(tmp_path):
  with pytest.raises(FileNotFoundError):
    rebuild_manifest(tmp_path)

def test_cli_requires_inputs_unless_repairing(tmp_path, monkeypatch, capsys):
  monkeypatch.setattr(sys, 'argv', ['build_shards'])
  with pytest.raises(SystemExit):
    build_shards.main()

from trainer.dataset import build_parts, iter_batches, part_name

def three_months(tmp_path):
  dl = tmp_path / 'dl'
  dl.mkdir(exist_ok=True)
  for month, prefix in (('01', 'a'), ('02', 'b'), ('03', 'c')):
    good_zip(dl / f'lichess_elite_2023-{month}.zip', 8, prefix)
  return dl / 'lichess_elite_2023-*.zip'

def parallel(monkeypatch, capsys, tmp_path, *extra, out='shards'):
  return run_cli(monkeypatch, capsys, three_months(tmp_path), '--out', tmp_path / out, '--workers', 2, '--val-fraction', 0.25, '--shard-size', 16, *extra)

def test_parallel_build_merges_every_file_into_one_loadable_dataset(tmp_path, monkeypatch, capsys):
  out = parallel(monkeypatch, capsys, tmp_path)
  assert '0 of 3 files already finished' in out
  assert 'train: 18 games, 84 positions' in out and 'val: 6 games, 36 positions' in out
  train, val = ShardDataset(tmp_path / 'shards' / 'train'), ShardDataset(tmp_path / 'shards' / 'val')
  assert len(train) == 84 and len(val) == 36
  planes, policy, value = train[0]
  assert planes.shape == (18, 8, 8)
  assert sum(len(b[1]) for b in iter_batches(tmp_path / 'shards' / 'train', 10, seed=1)) == 84

def test_parallel_build_is_resumable_and_only_rebuilds_unfinished_files(tmp_path, monkeypatch, capsys):
  parallel(monkeypatch, capsys, tmp_path)
  parts = tmp_path / 'shards' / '_parts'
  before = {p.parent.parent.name: p.stat().st_mtime_ns for p in parts.glob('*/train/shard_00000.npz')}
  out = parallel(monkeypatch, capsys, tmp_path)
  assert '3 of 3 files already finished, building 0' in out and 'train: 18 games' in out
  (parts / 'lichess_elite_2023-02.zip' / 'DONE').unlink()
  out = parallel(monkeypatch, capsys, tmp_path)
  assert '2 of 3 files already finished, building 1' in out and 'train: 18 games' in out
  after = {p.parent.parent.name: p.stat().st_mtime_ns for p in parts.glob('*/train/shard_00000.npz')}
  assert before['lichess_elite_2023-01.zip'] == after['lichess_elite_2023-01.zip']
  assert before['lichess_elite_2023-02.zip'] != after['lichess_elite_2023-02.zip']

def test_parallel_build_applies_the_filters_per_file(tmp_path, monkeypatch, capsys):
  out = parallel(monkeypatch, capsys, tmp_path, '--only-checkmates')
  assert 'train: 9 games' in out and 'val: 3 games' in out

def test_parallel_build_with_a_limit_per_file(tmp_path, monkeypatch, capsys):
  out = parallel(monkeypatch, capsys, tmp_path, '--max-games-per-file', 4)
  assert 'train: 9 games' in out and 'val: 3 games' in out

def test_parallel_mode_skips_unreadable_files_and_reports_failures(tmp_path):
  dl = tmp_path / 'dl'
  dl.mkdir()
  good_zip(dl / 'a.zip', 8, 'a')
  messages = []
  merged, failed = build_parts([dl / 'a.zip', dl / 'missing.zip'], tmp_path / 'shards', workers=2, progress=messages.append, val_fraction=0.25, shard_size=16)
  assert failed == ['missing.zip'] and merged['train']['num_games'] == 6
  assert any('FAILED missing.zip' in m for m in messages)

def test_option_conflicts_are_rejected(tmp_path, monkeypatch):
  for extra in (['--workers', '2', '--max-games', '5'], ['--max-games-per-file', '5']):
    monkeypatch.setattr(sys, 'argv', ['build_shards', str(three_months(tmp_path)), '--out', str(tmp_path / 'x'), *extra])
    with pytest.raises(SystemExit):
      build_shards.main()

def test_part_names_must_be_unique(tmp_path):
  (tmp_path / 'a').mkdir()
  (tmp_path / 'b').mkdir()
  with pytest.raises(ValueError):
    build_parts([good_zip(tmp_path / 'a' / 'm.zip'), good_zip(tmp_path / 'b' / 'm.zip')], tmp_path / 'shards')

def test_part_names_are_filesystem_safe():
  assert part_name('/data/lichess elite (1).zip') == 'lichess_elite__1_.zip'

def test_changing_the_options_rebuilds_instead_of_reusing_stale_parts(tmp_path, monkeypatch, capsys):
  first = parallel(monkeypatch, capsys, tmp_path)
  assert 'train: 18 games' in first and 'val: 6 games' in first
  monkeypatch.setattr(sys, 'argv', ['build_shards', str(three_months(tmp_path)), '--out', str(tmp_path / 'shards'), '--workers', '2', '--val-fraction', '0.5', '--shard-size', '16'])
  build_shards.main()
  second = capsys.readouterr().out
  assert '0 of 3 files already finished, building 3' in second and 'train: 12 games' in second and 'val: 12 games' in second

def test_incremental_builds_keep_earlier_months_after_their_zips_are_deleted(tmp_path, monkeypatch, capsys):
  dl = tmp_path / 'dl'
  dl.mkdir()
  for month, prefix in (('01', 'a'), ('02', 'b')):
    good_zip(dl / f'lichess_elite_2023-{month}.zip', 8, prefix)
  args = ['--out', tmp_path / 'shards', '--workers', 2, '--val-fraction', 0.25, '--shard-size', 16]
  first = run_cli(monkeypatch, capsys, dl / 'lichess_elite_2023-0[12].zip', *args)
  assert 'train: 12 games' in first
  for old in dl.glob('*.zip'):
    old.unlink()
  good_zip(dl / 'lichess_elite_2023-03.zip', 8, 'c')
  second = run_cli(monkeypatch, capsys, dl / 'lichess_elite_2023-03.zip', *args)
  assert '0 of 1 files already finished, building 1' in second and 'train: 18 games' in second and 'val: 6 games' in second
  assert len(ShardDataset(tmp_path / 'shards' / 'train')) == 84

def test_parts_built_with_other_options_are_left_out_of_the_merge_with_a_message(tmp_path):
  a, b = good_zip(tmp_path / 'a.zip', 8, 'a'), good_zip(tmp_path / 'b.zip', 8, 'b')
  build_parts([a], tmp_path / 'shards', workers=1, progress=lambda m: None, val_fraction=0.25, shard_size=16)
  messages = []
  merged, failed = build_parts([b], tmp_path / 'shards', workers=1, progress=messages.append, val_fraction=0.5, shard_size=16)
  assert failed == [] and merged['train']['parts'] == ['b.zip']
  assert any('different options' in m and 'a.zip' in m for m in messages)

def test_unknown_options_are_rejected(tmp_path):
  with pytest.raises(ValueError):
    build_parts([good_zip(tmp_path / 'a.zip')], tmp_path / 'shards', bogus=1)