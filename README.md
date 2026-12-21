# CLUE
A chess engine written from scratch in Python: own move generator, alpha-beta Minimax, and a small ResNet policy/value network trained on Lichess Elite games. Mostly built to learn how AlphaZero-style engines work, so it's not trying to beat Stockfish.

## Overview
The engine has two brains. The classic one is Minimax with alpha-beta pruning and a handwritten evaluation, kinda the baseline. The other is a 3.7million parameter ResNet that looks at a position and predicts the next move (policy) and who's winning (value). It's trained on ~6 million positions from Lichess Elite games, but there's no search on top of it yet, so for now it just picks moves straight from the policy. Everything, from the rules to PGN parsing to the training scripts, is in this repo.

## How to use:
1. Clone this repository:
	```shell
	git clone https://github.com/delveopers/CLUE/
	cd clue
	```

2. Install Dependencies:
	```shell
	pip install -r requirements.txt
	```

3. Play against the Minimax engine:
	```shell
	python run.py
	```

4. Train your own network:
	1. Download some monthly files from the [Lichess Elite Database](https://database.nikonoel.fr/), keep them zipped.
	2. Build the training shards, train/val is split by game:
		```shell
		python -m trainer.build_shards lichess_elite_*.zip --out shards --workers 8 --min-seconds 300 --min-plies 16
		```
	3. Train, you'll want a GPU for this:
		```shell
		python -m trainer.train --data shards --out runs/first --epochs 10
		```

5. Run the tests:
	```shell
	pytest tests/
	```

## Architecture:
### Highlights
1. **Rules Engine:** Hand-written move generation with castling, en passant, promotion, checkmate/stalemate, 50-move and repetition draws. Moves are played and undone in place (`make_move` / `unmake_move`), positions have Zobrist hashes, and FEN/PGN are supported.
2. **Position Encoding:** 18 planes of 8x8 (pieces, castling rights, en passant), always from the side-to-move's point of view. The board is flipped for black, so one network plays both colors.
3. **Move Encoding:** AlphaZero-style 8x8x73 = 4,672 possible actions, with the same flip as the positions.
4. **Network:** ResNet with 10 residual blocks x 128 channels. The policy head outputs 73 planes over the board, the value head ends in `tanh`, so it's in [-1, 1].
5. **Search:** Minimax with alpha-beta and move ordering, depth 2 by default. MCTS isn't added yet.

## How it works?
Give it a position and it returns a probability for every legal move plus a value for the side to move. Use `predict` to get them:

```python
from engine.chess.state import GameState
from engine.chess.fen import square_to_algebraic as sq
from engine.nn.model import load_checkpoint, predict

model, _ = load_checkpoint('runs/first/best.pt')
moves, probs, value = predict(model, GameState.initial())

best = moves[probs.argmax()]
print(sq(*best.from_square) + sq(*best.to_square), f'{probs.max():.0%}')
```

From the starting position the trained model goes for `e2e4` (52%), then `d2d4` (29%), `g1f3` (8%) and `c2c4` (5.5%).

## Training Summary:
Trained on ~58k Lichess Elite games (2023-2025, 5+ minute time controls), roughly 6.3million positions, with 1% of the games held out for validation. 10 epochs on a Tesla T4 on Lightning AI Studio, about 23 minutes per epoch. The best checkpoint is from epoch 5, after that it starts overfitting. On held-out games it picks the same move as the human ~46% of the time (top-5: ~85%). Value error is ~0.5 against 0.61 for always guessing 0, so the value head is only a weak signal for now.

Next up: playing it against Minimax, MCTS, more data and self-play.

## Contribution
Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.
Please make sure to update tests as appropriate.

## License
See [LICENSE](LICENSE).