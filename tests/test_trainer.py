import json
import logging
import math
import random
import re
import sys
import pytest

torch = pytest.importorskip('torch')
import torch.nn.functional as F

from engine.chess.state import GameState
from engine.chess.fen import to_fen
from engine.chess.rules import legal_moves
from engine.chess.pgn import ResolvedGame
from engine.encoding.move_encoder import move_to_index, ACTION_SPACE_SIZE
from engine.nn.model import ChessNet, ModelConfig, load_checkpoint, predict
from trainer.dataset import build_split_dataset
from trainer.train import TrainConfig, Meter, lr_factor, evaluate, train, main as train_main
from trainer import build_shards

SMALL = dict(channels=16, blocks=2, batch_size=64, lr=3e-3, device='cpu')

def make_game(rng, plies=24):
  state = GameState.initial()
  for _ in range(rng.randint(4, 12)):
    moves = legal_moves(state)
    if not moves: break
    state.make_move(rng.choice(moves))
  start_fen, played = to_fen(state), []
  for _ in range(plies):
    moves = legal_moves(state)
    if not moves: break
    move = min(moves, key=lambda m: move_to_index(m, state))
    played.append(move)
    state.make_move(move)
  return ResolvedGame({}, start_fen, played, rng.choice([1, -1, 0]))

@pytest.fixture(scope='module')
def shards(tmp_path_factory):
  root = tmp_path_factory.mktemp('shards')
  rng = random.Random(0)
  build_split_dataset((make_game(rng) for _ in range(200)), root, val_fraction=0.1, shard_size=2048)
  return root

@pytest.fixture(scope='module')
def trained(shards, tmp_path_factory):
  out = tmp_path_factory.mktemp('run')
  history = train(TrainConfig(train_dir=str(shards / 'train'), val_dir=str(shards / 'val'), out_dir=str(out), epochs=4, **SMALL))
  return out, history

def test_meter_computes_known_metrics():
  logits = -torch.arange(ACTION_SPACE_SIZE).float().repeat(3, 1) * 0.001
  logits[0, 5], logits[1, 100], logits[1, 7], logits[2, 200] = 10, 10, 5, 10
  target_policy = torch.tensor([5, 7, 9])
  value, target_value = torch.tensor([0.5, -0.5, 0.2]), torch.tensor([1.0, -1.0, 0.0])
  meter = Meter(value_weight=2.0)
  meter.add(logits, value, target_policy, target_value)
  s = meter.summary()
  expected_policy = F.cross_entropy(logits, target_policy).item()
  assert s['samples'] == 3
  assert s['policy_loss'] == pytest.approx(expected_policy, rel=1e-5)
  assert s['value_loss'] == pytest.approx((0.25 + 0.25 + 0.04) / 3)
  assert s['loss'] == pytest.approx(expected_policy + 2.0 * s['value_loss'], rel=1e-5)
  assert s['top1'] == pytest.approx(1 / 3) and s['top5'] == pytest.approx(2 / 3)
  assert s['value_baseline_mse'] == pytest.approx(2 / 3)
  assert s['value_sign_accuracy'] == 1.0

def test_meter_accumulates_across_batches_by_sample_count():
  logits = -torch.arange(ACTION_SPACE_SIZE).float().repeat(4, 1)
  meter = Meter()
  meter.add(logits[:1], torch.zeros(1), torch.tensor([0]), torch.zeros(1))
  meter.add(logits[1:], torch.zeros(3), torch.tensor([0, 1, 2]), torch.zeros(3))
  assert meter.summary()['samples'] == 4 and meter.summary()['top1'] == pytest.approx(0.5)

def test_empty_meter_does_not_divide_by_zero():
  assert Meter().summary()['loss'] == 0.0

def test_lr_schedule_warms_up_then_decays_to_the_floor():
  total, warmup = 100, 10
  factors = [lr_factor(step, total, warmup) for step in range(total + 20)]
  assert factors[0] == pytest.approx(0.1) and factors[warmup - 1] == pytest.approx(1.0)
  assert all(a <= b for a, b in zip(factors[:warmup], factors[1:warmup]))
  assert all(a >= b - 1e-12 for a, b in zip(factors[warmup:], factors[warmup + 1:]))
  assert factors[-1] == pytest.approx(0.01)

def test_untrained_model_starts_near_the_uniform_policy_loss(shards):
  torch.manual_seed(0)
  summary = evaluate(ChessNet(ModelConfig(channels=16, blocks=2)), shards / 'val', 64, torch.device('cpu'))
  assert abs(summary['policy_loss'] - math.log(ACTION_SPACE_SIZE)) < 1.0
  assert summary['top1'] < 0.1

def test_evaluate_does_not_modify_the_model_and_restores_mode(shards):
  torch.manual_seed(0)
  model = ChessNet(ModelConfig(channels=16, blocks=2)).train()
  before = {k: v.clone() for k, v in model.state_dict().items()}
  evaluate(model, shards / 'val', 64, torch.device('cpu'))
  assert model.training
  assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())

def test_training_writes_history_logs_and_checkpoints(trained):
  out, history = trained
  assert [r['epoch'] for r in history] == [1, 2, 3, 4]
  lines = [json.loads(line) for line in (out / 'metrics.jsonl').read_text().splitlines()]
  assert [r['epoch'] for r in lines] == [1, 2, 3, 4]
  assert (out / 'last.pt').exists() and (out / 'best.pt').exists()
  assert all(math.isfinite(r['train']['loss']) and math.isfinite(r['val']['loss']) for r in history)

def test_training_loss_decreases(trained):
  _, history = trained
  assert history[-1]['train']['loss'] < history[0]['train']['loss']

def test_model_learns_held_out_games_far_above_chance(trained):
  _, history = trained
  assert history[-1]['val']['top1'] > 0.4
  assert history[-1]['val']['top5'] > 0.7
  assert history[-1]['val']['policy_loss'] < math.log(ACTION_SPACE_SIZE) - 3

def test_value_is_evaluated_against_the_always_zero_baseline(trained):
  _, history = trained
  val = history[-1]['val']
  assert val['value_baseline_mse'] > 0 and math.isfinite(val['value_loss'])

def test_best_checkpoint_tracks_the_lowest_validation_loss_and_is_usable(trained):
  out, history = trained
  model, extra = load_checkpoint(out / 'best.pt')
  best_epoch = min(history, key=lambda r: r['val']['loss'])
  assert extra['epoch'] == best_epoch['epoch'] and extra['score'] == pytest.approx(best_epoch['val']['loss'])
  moves, probs, value = predict(model, GameState.initial())
  assert len(moves) == len(probs) == 20 and abs(probs.sum() - 1) < 1e-5

def test_resume_continues_from_the_saved_epoch_with_trained_weights(shards, tmp_path):
  common = dict(train_dir=str(shards / 'train'), val_dir=str(shards / 'val'), **SMALL)
  first = train(TrainConfig(out_dir=str(tmp_path / 'a'), epochs=1, **common))
  second = train(TrainConfig(out_dir=str(tmp_path / 'b'), epochs=2, resume=str(tmp_path / 'a' / 'last.pt'), **common))
  assert [r['epoch'] for r in second] == [2]
  assert second[0]['train']['loss'] < first[0]['train']['loss']
  assert torch.load(tmp_path / 'b' / 'last.pt')['epoch'] == 2

def test_training_without_a_validation_set_tracks_train_loss(shards, tmp_path):
  history = train(TrainConfig(train_dir=str(shards / 'train'), out_dir=str(tmp_path), epochs=1, **SMALL))
  assert 'val' not in history[0] and (tmp_path / 'best.pt').exists()

def test_dataset_smaller_than_one_batch_is_rejected(shards, tmp_path):
  with pytest.raises(ValueError):
    train(TrainConfig(train_dir=str(shards / 'val'), out_dir=str(tmp_path), epochs=1, **{**SMALL, 'batch_size': 100000}))

def test_train_command_line(shards, tmp_path, monkeypatch):
  argv = ['train', '--data', str(shards), '--out', str(tmp_path), '--epochs', '1', '--channels', '16', '--blocks', '2', '--batch-size', '64', '--device', 'cpu']
  monkeypatch.setattr(sys, 'argv', argv)
  train_main()
  assert json.loads((tmp_path / 'metrics.jsonl').read_text().splitlines()[0])['epoch'] == 1

def test_build_shards_command_line(tmp_path, monkeypatch, capsys):
  fools = '[Event "f"]\n[Result "0-1"]\n[WhiteElo "1900"]\n[BlackElo "2000"]\n\n1. f3 e5 2. g4 Qh4# 0-1\n'
  unknown = '[Event "u"]\n[Result "*"]\n[WhiteElo "1900"]\n[BlackElo "2000"]\n\n1. e4 e5 *\n'
  low = '[Event "l"]\n[Result "1-0"]\n[WhiteElo "1000"]\n[BlackElo "1100"]\n\n1. e4 e5 1-0\n'
  pgn = tmp_path / 'games.pgn'
  pgn.write_text('\n'.join([fools] * 9 + [unknown, low]), encoding='utf-8')
  monkeypatch.setattr(sys, 'argv', ['build', str(pgn), '--out', str(tmp_path / 'shards'), '--val-fraction', '0.25', '--min-elo', '1800', '--shard-size', '16'])
  build_shards.main()
  printed = capsys.readouterr().out
  assert 'train: 7 games, 28 positions' in printed and 'val: 2 games, 8 positions' in printed
  assert 'skipped for unknown result: 1' in printed

def step_lines(caplog):
  return [r.getMessage() for r in caplog.records if ' step ' in r.getMessage()]

def test_training_reports_step_progress_with_throughput_and_eta(shards, tmp_path, caplog):
  with caplog.at_level(logging.INFO, logger='trainer.train'):
    train(TrainConfig(train_dir=str(shards / 'train'), out_dir=str(tmp_path), epochs=1, log_every=20, **SMALL))
  lines = step_lines(caplog)
  assert len(lines) >= 2
  assert 'positions/s' in lines[0] and 'left in this epoch' in lines[0] and 'step 20/' in lines[0]

def test_step_progress_can_be_turned_off(shards, tmp_path, caplog):
  with caplog.at_level(logging.INFO, logger='trainer.train'):
    train(TrainConfig(train_dir=str(shards / 'train'), out_dir=str(tmp_path), epochs=1, log_every=0, **SMALL))
  assert step_lines(caplog) == []

def test_first_progress_line_arrives_early_even_with_a_large_interval(shards, tmp_path, caplog):
  with caplog.at_level(logging.INFO, logger='trainer.train'):
    train(TrainConfig(train_dir=str(shards / 'train'), out_dir=str(tmp_path), epochs=1, log_every=10000, **SMALL))
  lines = step_lines(caplog)
  step, steps = map(int, re.search(r'step (\d+)/(\d+)', lines[0]).groups())
  assert len(lines) == 1 and step == min(100, steps)

def test_log_every_is_a_command_line_option(shards, tmp_path, monkeypatch, caplog):
  argv = ['train', '--data', str(shards), '--out', str(tmp_path), '--epochs', '1', '--channels', '16', '--blocks', '2', '--batch-size', '64', '--device', 'cpu', '--log-every', '25']
  monkeypatch.setattr(sys, 'argv', argv)
  with caplog.at_level(logging.INFO, logger='trainer.train'):
    train_main()
  assert any('step 25/' in line for line in step_lines(caplog))

def test_steps_per_epoch_caps_each_epoch(shards, tmp_path):
  history = train(TrainConfig(train_dir=str(shards / 'train'), out_dir=str(tmp_path), epochs=2, steps_per_epoch=20, **SMALL))
  assert [r['train']['samples'] for r in history] == [20 * 64, 20 * 64]

def test_a_cap_larger_than_the_data_changes_nothing(shards, tmp_path):
  capped = train(TrainConfig(train_dir=str(shards / 'train'), out_dir=str(tmp_path / 'a'), epochs=1, steps_per_epoch=10 ** 6, **SMALL))
  plain = train(TrainConfig(train_dir=str(shards / 'train'), out_dir=str(tmp_path / 'b'), epochs=1, **SMALL))
  assert capped[0]['train']['samples'] == plain[0]['train']['samples']
  assert capped[0]['train']['loss'] == pytest.approx(plain[0]['train']['loss'], rel=1e-5)

def test_capped_epochs_cover_different_data_each_epoch_and_still_learn(shards, tmp_path):
  history = train(TrainConfig(train_dir=str(shards / 'train'), val_dir=str(shards / 'val'), out_dir=str(tmp_path), epochs=6, steps_per_epoch=25, **SMALL))
  assert history[-1]['val']['top1'] > history[0]['val']['top1']

def test_amp_flag_on_cpu_falls_back_to_full_precision_with_a_warning(shards, tmp_path, caplog):
  with caplog.at_level(logging.WARNING, logger='trainer.train'):
    amp = train(TrainConfig(train_dir=str(shards / 'train'), out_dir=str(tmp_path / 'a'), epochs=1, amp=True, **SMALL))
  plain = train(TrainConfig(train_dir=str(shards / 'train'), out_dir=str(tmp_path / 'b'), epochs=1, **SMALL))
  assert 'needs a CUDA GPU' in caplog.text
  assert amp[0]['train']['loss'] == pytest.approx(plain[0]['train']['loss'], rel=1e-5)

def test_new_options_are_command_line_flags(shards, tmp_path, monkeypatch):
  argv = ['train', '--data', str(shards), '--out', str(tmp_path), '--epochs', '2', '--channels', '16', '--blocks', '2', '--batch-size', '64', '--device', 'cpu', '--steps-per-epoch', '10', '--amp']
  monkeypatch.setattr(sys, 'argv', argv)
  train_main()
  rows = [json.loads(line) for line in (tmp_path / 'metrics.jsonl').read_text().splitlines()]
  assert [r['train']['samples'] for r in rows] == [640, 640]

@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')
def test_mixed_precision_trains_on_a_gpu(shards, tmp_path):
  history = train(TrainConfig(train_dir=str(shards / 'train'), val_dir=str(shards / 'val'), out_dir=str(tmp_path), epochs=3, amp=True, **{**SMALL, 'device': 'cuda'}))
  assert all(math.isfinite(r['train']['loss']) and math.isfinite(r['val']['loss']) for r in history)
  assert history[-1]['train']['loss'] < history[0]['train']['loss']
  state = torch.load(tmp_path / 'last.pt')
  assert state['scaler'] and state['scaler']['scale'] > 0
  resumed = train(TrainConfig(train_dir=str(shards / 'train'), out_dir=str(tmp_path / 'again'), epochs=4, amp=True, resume=str(tmp_path / 'last.pt'), **{**SMALL, 'device': 'cuda'}))
  assert [r['epoch'] for r in resumed] == [4]