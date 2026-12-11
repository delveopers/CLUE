import json, logging, multiprocessing
import random, re, shutil, zlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import OrderedDict
from pathlib import Path
from engine.chess import rules
from engine.chess.pgn import replay, load_pgn_file
from engine.encoding.position_encoder import encode, NUM_PLANES
from engine.encoding.move_encoder import move_to_index, ACTION_SPACE_SIZE

MANIFEST = 'manifest.json'

logger = logging.getLogger(__name__)

class ShardWriter:
  def __init__(self, out_dir, shard_size=4096, shuffle_buffer=None, shuffle=True, seed=0):
    self.out_dir = Path(out_dir)
    self.out_dir.mkdir(parents=True, exist_ok=True)
    self.shard_size, self.shuffle = shard_size, shuffle
    self.shuffle_buffer = shuffle_buffer or shard_size * 8
    self.rng = np.random.default_rng(seed)
    self.planes, self.policy, self.value, self.shards = [], [], [], []

  def add(self, planes, policy, value):
    self.planes.append(planes)
    self.policy.append(policy)
    self.value.append(value)
    if len(self.policy) >= self.shuffle_buffer:
      self._write(final=False)

  def _write(self, final):
    count = len(self.policy)
    if count == 0: return

    planes, policy, value = np.stack(self.planes), np.array(self.policy, dtype=np.int16), np.array(self.value, dtype=np.int8)
    if self.shuffle:
      order = self.rng.permutation(count)
      planes, policy, value = planes[order], policy[order], value[order]

    full = count if final else (count // self.shard_size) * self.shard_size
    for start in range(0, full, self.shard_size):
      stop = min(start + self.shard_size, full)
      name = f'shard_{len(self.shards):05d}.npz'
      np.savez_compressed(self.out_dir / name, planes=planes[start:stop], policy=policy[start:stop], value=value[start:stop])
      self.shards.append({'file': name, 'count': stop - start})
    self.planes, self.policy, self.value = list(planes[full:]), list(policy[full:]), list(value[full:])

  def close(self, games_used=0, games_skipped=0):
    self._write(final=True)
    manifest = {'num_planes': NUM_PLANES, 'action_space_size': ACTION_SPACE_SIZE, 'shard_size': self.shard_size, 'num_positions': sum(s['count'] for s in self.shards), 'num_games': games_used, 'games_skipped_unknown_result': games_skipped, 'shards': self.shards}
    (self.out_dir / MANIFEST).write_text(json.dumps(manifest, indent=2))
    return manifest

def _add_game(writer, game):
  for state, move in replay(game):
    writer.add(encode(state).astype(np.uint8), move_to_index(move, state), game.result * state.side_to_move)

def build_dataset(games, out_dir, shard_size=4096, shuffle_buffer=None, shuffle=True, seed=0, max_games=None):
  writer = ShardWriter(out_dir, shard_size, shuffle_buffer, shuffle, seed)
  games_used = games_skipped = 0
  try:
    for game in games:
      if max_games is not None and games_used >= max_games: break
      if game.result is None:
        games_skipped += 1
        continue
      _add_game(writer, game)
      games_used += 1
  finally:
    manifest = writer.close(games_used, games_skipped)
  return manifest

def _headers(item):
  return getattr(item, 'headers', item)

def elo_of(item):
  headers, ratings = _headers(item), []
  for key in ('WhiteElo', 'BlackElo'):
    try: ratings.append(int(headers[key]))
    except (KeyError, ValueError): return None
  return min(ratings)

def estimated_seconds(item):
  base, _, increment = _headers(item).get('TimeControl', '').partition('+')
  try: return int(base) + 40 * int(increment or 0)
  except ValueError: return None

def make_header_filter(min_elo=None, min_seconds=None, sample_fraction=None, seed=0):
  rng = random.Random(seed)
  def accept(headers):
    if min_elo is not None and (elo_of(headers) or 0) < min_elo: return False
    if min_seconds is not None and (estimated_seconds(headers) or -1) < min_seconds: return False
    return sample_fraction is None or rng.random() < sample_fraction
  return accept

def ends_in_checkmate(game):
  state = None
  for state, _ in replay(game): pass
  return state is not None and rules.result(state) in (rules.WHITE_WIN, rules.BLACK_WIN)

def filter_games(games, min_elo=None, min_seconds=None, only_checkmates=False, min_plies=None):
  accept = make_header_filter(min_elo, min_seconds)
  for game in games:
    if not accept(game.headers): continue
    if min_plies is not None and len(game.moves) < min_plies: continue
    if only_checkmates and not ends_in_checkmate(game): continue
    yield game

def build_split_dataset(games, out_dir, val_fraction=0.02, shard_size=4096, shuffle_buffer=None, seed=0, max_games=None, log_every=1000):
  out_dir, period = Path(out_dir), max(2, round(1 / val_fraction))
  writers = {name: ShardWriter(out_dir / name, shard_size, shuffle_buffer, True, seed) for name in ('train', 'val')}
  counts, positions, skipped = {'train': 0, 'val': 0}, {'train': 0, 'val': 0}, 0

  try:
    for game in games:
      used = counts['train'] + counts['val']
      if max_games is not None and used >= max_games: break
      if game.result is None:
        skipped += 1
        continue

      name = 'val' if used % period == period - 1 else 'train'
      _add_game(writers[name], game)
      counts[name] += 1
      positions[name] += len(game.moves)

      if (used + 1) % log_every == 0:
        logger.info('%d games (%d train / %d val positions)', used + 1, positions['train'], positions['val'])

  finally:
    manifests = {name: writers[name].close(counts[name], skipped if name == 'train' else 0) for name in writers}
    logger.info('finalised %d train / %d val positions', manifests['train']['num_positions'], manifests['val']['num_positions'])

  return manifests

def rebuild_manifest(directory):
  directory = Path(directory)
  shards = []

  for path in sorted(directory.glob('shard_*.npz')):
    with np.load(path) as archive:
      shards.append({'file': path.name, 'count': int(len(archive['policy']))})

  if not shards:
    raise FileNotFoundError(f'no shard files in {directory}')

  manifest = {'num_planes': NUM_PLANES, 'action_space_size': ACTION_SPACE_SIZE, 'shard_size': max(s['count'] for s in shards), 'num_positions': sum(s['count'] for s in shards), 'num_games': None, 'games_skipped_unknown_result': None, 'recovered': True, 'shards': shards}
  (directory / MANIFEST).write_text(json.dumps(manifest, indent=2))
  return manifest

PART_DONE = 'DONE'
PART_DEFAULTS = {'val_fraction': 0.02, 'shard_size': 4096, 'seed': 0, 'max_games': None, 'min_elo': None, 'min_seconds': None, 'sample_fraction': None, 'min_plies': None, 'only_checkmates': False}

def part_name(path):
  return re.sub(r'[^A-Za-z0-9_.-]', '_', Path(path).name)

def build_part(path, part_dir, signature=None, **options):
  part_dir = Path(part_dir)
  shutil.rmtree(part_dir, ignore_errors=True)

  o = {**PART_DEFAULTS, **options}
  header_filter = make_header_filter(o['min_elo'], o['min_seconds'], o['sample_fraction'], o['seed'])
  games = filter_games(load_pgn_file(path, header_filter=header_filter), min_plies=o['min_plies'], only_checkmates=o['only_checkmates'])
  manifests = build_split_dataset(games, part_dir, o['val_fraction'], o['shard_size'], None, o['seed'], o['max_games'], log_every=10 ** 9)

  (part_dir / PART_DONE).write_text(json.dumps(signature or {}, sort_keys=True))
  return {name: {'num_games': m['num_games'], 'num_positions': m['num_positions']} for name, m in manifests.items()}

def merge_parts(out_dir, names):
  out_dir, merged = Path(out_dir), {}
  for split in ('train', 'val'):
    shards, games, skipped = [], 0, 0

    for name in names:
      manifest = json.loads((out_dir / '_parts' / name / split / MANIFEST).read_text())
      shards += [{'file': f'../_parts/{name}/{split}/{s["file"]}', 'count': s['count']} for s in manifest['shards']]
      games += manifest['num_games'] or 0
      skipped += manifest['games_skipped_unknown_result'] or 0

    (out_dir / split).mkdir(parents=True, exist_ok=True)
    merged[split] = {'num_planes': NUM_PLANES, 'action_space_size': ACTION_SPACE_SIZE, 'shard_size': max((s['count'] for s in shards), default=0), 'num_positions': sum(s['count'] for s in shards), 'num_games': games, 'games_skipped_unknown_result': skipped, 'parts': list(names), 'shards': shards}
    (out_dir / split / MANIFEST).write_text(json.dumps(merged[split], indent=2))
  return merged

def build_parts(paths, out_dir, workers=1, progress=print, **options):
  unknown = set(options) - set(PART_DEFAULTS)
  if unknown:
    raise ValueError(f'unknown options: {sorted(unknown)}')

  options = {**PART_DEFAULTS, **options}
  signature = json.dumps(options, sort_keys=True)
  out_dir, names = Path(out_dir), [part_name(p) for p in paths]

  if len(set(names)) != len(names):
    raise ValueError('input files must have distinct names')

  def status(name):
    marker = out_dir / '_parts' / name / PART_DONE
    return 'missing' if not marker.exists() else ('current' if marker.read_text() == signature else 'stale')

  todo = [(p, n) for p, n in zip(paths, names) if status(n) != 'current']
  progress(f'{len(names) - len(todo)} of {len(names)} files already finished, building {len(todo)} with {workers} worker(s)')

  failed = []
  with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
    futures = {pool.submit(build_part, p, out_dir / '_parts' / n, json.loads(signature), **{**options, 'seed': options['seed'] + zlib.crc32(n.encode()) % 1000003}): n for p, n in todo}
    for count, future in enumerate(as_completed(futures), start=1):
      try:
        stats = future.result()
        progress(f'[{count}/{len(todo)}] {futures[future]}: {sum(s["num_games"] for s in stats.values()):,} games, {sum(s["num_positions"] for s in stats.values()):,} positions')
      except Exception as error:
        failed.append(futures[future])
        progress(f'FAILED {futures[future]}: {type(error).__name__}: {error}')

  on_disk = sorted(d.name for d in (out_dir / '_parts').iterdir() if d.is_dir()) if (out_dir / '_parts').exists() else []
  current = [n for n in on_disk if status(n) == 'current']
  stale = [n for n in on_disk if status(n) == 'stale']
  if stale:
    progress(f'ignoring {len(stale)} finished file(s) built with different options: {", ".join(stale)}')
  return (merge_parts(out_dir, current) if current else None), failed

class ShardDataset:
  def __init__(self, directory, cache_size=2):
    self.directory, self.cache_size, self._cache = Path(directory), cache_size, OrderedDict()
    manifest = json.loads((self.directory / MANIFEST).read_text())
    if manifest['num_planes'] != NUM_PLANES or manifest['action_space_size'] != ACTION_SPACE_SIZE:
      raise ValueError(f'dataset was built with planes={manifest["num_planes"]}, actions={manifest["action_space_size"]}; current encoding is planes={NUM_PLANES}, actions={ACTION_SPACE_SIZE}')

    self.shards = manifest['shards']
    self.offsets = np.cumsum([0] + [s['count'] for s in self.shards])

  def __len__(self):
    return int(self.offsets[-1])

  def load_shard(self, shard_index):
    if shard_index in self._cache:
      self._cache.move_to_end(shard_index)
      return self._cache[shard_index]

    with np.load(self.directory / self.shards[shard_index]['file']) as archive:
      data = {key: archive[key] for key in archive.files}
    self._cache[shard_index] = data

    if len(self._cache) > self.cache_size:
      self._cache.popitem(last=False)
    return data

  def __getitem__(self, index):
    if index < 0: index += len(self)
    if not 0 <= index < len(self): raise IndexError(index)

    shard_index = int(np.searchsorted(self.offsets, index, side='right') - 1)
    data, local = self.load_shard(shard_index), index - int(self.offsets[shard_index])
    return data['planes'][local].astype(np.float32), np.int64(data['policy'][local]), np.float32(data['value'][local])

def _to_batch(planes, policy, value):
  return planes.astype(np.float32), policy.astype(np.int64), value.astype(np.float32)

def iter_batches(directory, batch_size, shuffle=True, seed=0, drop_last=False):
  dataset, rng = ShardDataset(directory), np.random.default_rng(seed)
  order = rng.permutation(len(dataset.shards)) if shuffle else range(len(dataset.shards))
  carry = None

  for shard_index in order:
    data = dataset.load_shard(int(shard_index))
    planes, policy, value = data['planes'], data['policy'], data['value']

    if shuffle:
      perm = rng.permutation(len(policy))
      planes, policy, value = planes[perm], policy[perm], value[perm]
    if carry is not None:
      planes, policy, value = np.concatenate([carry[0], planes]), np.concatenate([carry[1], policy]), np.concatenate([carry[2], value])

    full = (len(policy) // batch_size) * batch_size
    for start in range(0, full, batch_size):
      yield _to_batch(planes[start:start + batch_size], policy[start:start + batch_size], value[start:start + batch_size])
    carry = (planes[full:], policy[full:], value[full:])

  if carry is not None and len(carry[1]) > 0 and not drop_last:
    yield _to_batch(*carry)