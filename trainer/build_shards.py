import argparse, glob, logging
from engine.chess.pgn import load_pgn_file
from trainer.dataset import build_split_dataset, filter_games, make_header_filter

def expand(patterns):
  paths = []
  for pattern in patterns:
    paths += sorted(glob.glob(pattern)) or [pattern]
  return list(dict.fromkeys(paths))

def main():
  parser = argparse.ArgumentParser(description='Build train/val shard sets from PGN, PGN.zip or PGN.zst files (validation is split by game)')
  parser.add_argument('pgn', nargs='+', help='files or wildcards, e.g. lichess_elite_2023-*.zip')
  parser.add_argument('--out', required=True)
  parser.add_argument('--val-fraction', type=float, default=0.02)
  parser.add_argument('--max-games', type=int, help='stop after this many accepted games')
  parser.add_argument('--sample-fraction', type=float, help='randomly keep this fraction of eligible games, spread across all input files')
  parser.add_argument('--min-elo', type=int, help='keep games where both players are at least this rating')
  parser.add_argument('--min-seconds', type=int, help='keep games with base + 40 * increment of at least this many seconds (300 matches a 5 minute minimum)')
  parser.add_argument('--min-plies', type=int, help='drop games shorter than this many half-moves')
  parser.add_argument('--only-checkmates', action='store_true', help='keep only games that end in checkmate (biases the value labels: no draws, resignations or timeouts)')
  parser.add_argument('--shard-size', type=int, default=4096)
  parser.add_argument('--seed', type=int, default=0)
  args = parser.parse_args()
  logging.basicConfig(level=logging.INFO, format='%(message)s')

  header_filter = make_header_filter(args.min_elo, args.min_seconds, args.sample_fraction, args.seed)
  games = (game for path in expand(args.pgn) for game in load_pgn_file(path, header_filter=header_filter))
  games = filter_games(games, min_plies=args.min_plies, only_checkmates=args.only_checkmates)
  result = build_split_dataset(games, args.out, args.val_fraction, args.shard_size, None, args.seed, args.max_games)
  for name, manifest in result.items():
    print(f'{name}: {manifest["num_games"]} games, {manifest["num_positions"]} positions, {len(manifest["shards"])} shards')
  print(f'games skipped for unknown result: {result["train"]["games_skipped_unknown_result"]}')

if __name__ == '__main__':
  main()