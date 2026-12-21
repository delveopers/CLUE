import argparse, glob, logging, sys
from engine.chess.pgn import load_pgn_file, is_readable_archive
from trainer.dataset import build_parts, build_split_dataset, filter_games, make_header_filter, rebuild_manifest

def expand(patterns):
  paths = []
  for pattern in patterns:
    paths += sorted(glob.glob(pattern)) or [pattern]
  return list(dict.fromkeys(paths))

def main():
  parser = argparse.ArgumentParser(description='Build train/val shard sets from PGN, PGN.zip or PGN.zst files (validation is split by game)')
  parser.add_argument('pgn', nargs='*', help='files or wildcards, e.g. lichess_elite_2023-*.zip')
  parser.add_argument('--out')
  parser.add_argument('--repair', nargs='+', metavar='SHARD_DIR', help='rebuild manifest.json for shard folders left behind by a crashed build, then exit')
  parser.add_argument('--val-fraction', type=float, default=0.02)
  parser.add_argument('--max-games', type=int, help='stop after this many accepted games (single-process builds only)')
  parser.add_argument('--workers', type=int, help='build each input file as its own resumable part, this many files at a time; rerunning skips finished files')
  parser.add_argument('--max-games-per-file', type=int, help='with --workers: stop each file after this many accepted games')
  parser.add_argument('--sample-fraction', type=float, help='randomly keep this fraction of eligible games, spread across all input files')
  parser.add_argument('--min-elo', type=int, help='keep games where both players are at least this rating')
  parser.add_argument('--min-seconds', type=int, help='keep games with base + 40 * increment of at least this many seconds (300 matches a 5 minute minimum)')
  parser.add_argument('--min-plies', type=int, help='drop games shorter than this many half-moves')
  parser.add_argument('--only-checkmates', action='store_true', help='keep only games that end in checkmate (biases the value labels: no draws, resignations or timeouts)')
  parser.add_argument('--shard-size', type=int, default=4096)
  parser.add_argument('--seed', type=int, default=0)
  args = parser.parse_args()
  logging.basicConfig(level=logging.INFO, format='%(message)s')

  if args.repair:
    for directory in args.repair:
      manifest = rebuild_manifest(directory)
      print(f'{directory}: {manifest["num_positions"]} positions in {len(manifest["shards"])} shards')
    return
  if not args.pgn or not args.out:
    parser.error('pgn files and --out are required unless --repair is used')

  paths = expand(args.pgn)
  bad = [path for path in paths if not is_readable_archive(path)]
  if bad:
    print('WARNING: skipping unreadable input files (truncated or failed downloads?), re-download them:\n  ' + '\n  '.join(bad))
    paths = [path for path in paths if path not in bad]
  if not paths:
    sys.exit('no readable input files')

  if args.workers is not None:
    if args.max_games is not None:
      parser.error('--max-games is for single-process builds; with --workers use --max-games-per-file')
    merged, failed = build_parts(paths, args.out, args.workers, val_fraction=args.val_fraction, shard_size=args.shard_size, seed=args.seed, max_games=args.max_games_per_file, min_elo=args.min_elo, min_seconds=args.min_seconds, sample_fraction=args.sample_fraction, min_plies=args.min_plies, only_checkmates=args.only_checkmates)
    if merged is None:
      sys.exit('no file finished building')
    for name, manifest in merged.items():
      print(f'{name}: {manifest["num_games"]} games, {manifest["num_positions"]} positions, {len(manifest["shards"])} shards')
    if failed:
      print('WARNING: these files failed and are not in the dataset; rerun the same command to retry them:\n  ' + '\n  '.join(failed))
    return
  if args.max_games_per_file is not None:
    parser.error('--max-games-per-file needs --workers')

  header_filter = make_header_filter(args.min_elo, args.min_seconds, args.sample_fraction, args.seed)
  games = (game for path in paths for game in load_pgn_file(path, header_filter=header_filter))
  games = filter_games(games, min_plies=args.min_plies, only_checkmates=args.only_checkmates)
  result = build_split_dataset(games, args.out, args.val_fraction, args.shard_size, None, args.seed, args.max_games)
  for name, manifest in result.items():
    print(f'{name}: {manifest["num_games"]} games, {manifest["num_positions"]} positions, {len(manifest["shards"])} shards')
  print(f'games skipped for unknown result: {result["train"]["games_skipped_unknown_result"]}')

if __name__ == '__main__':
  main()