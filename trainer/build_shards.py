import argparse, json, logging
from engine.chess.pgn import load_pgn_file
from trainer.dataset import build_split_dataset, filter_games

def main():
  parser = argparse.ArgumentParser(description='Build train/val shard sets from PGN files (split by game)')
  parser.add_argument('pgn', nargs='+')
  parser.add_argument('--out', required=True)
  parser.add_argument('--val-fraction', type=float, default=0.02)
  parser.add_argument('--max-games', type=int)
  parser.add_argument('--min-elo', type=int, help='keep games where both players are at least this rating')
  parser.add_argument('--min-seconds', type=int, help='keep games with base + 40 * increment of at least this many seconds (180 drops bullet)')
  parser.add_argument('--shard-size', type=int, default=4096)
  parser.add_argument('--seed', type=int, default=0)
  args = parser.parse_args()
  logging.basicConfig(level=logging.INFO, format='%(message)s')

  games = filter_games((game for path in args.pgn for game in load_pgn_file(path)), args.min_elo, args.min_seconds)
  result = build_split_dataset(games, args.out, args.val_fraction, args.shard_size, None, args.seed, args.max_games)
  for name, manifest in result.items():
    print(f'{name}: {manifest["num_games"]} games, {manifest["num_positions"]} positions, {len(manifest["shards"])} shards')
  print(f'games skipped for unknown result: {result["train"]["games_skipped_unknown_result"]}')

if __name__ == '__main__':
  main()