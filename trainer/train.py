import argparse, json, logging
import math, time
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from engine.nn.model import ChessNet, ModelConfig, count_parameters, save_checkpoint
from trainer.dataset import ShardDataset, iter_batches

logger = logging.getLogger(__name__)

@dataclass
class TrainConfig:
  train_dir: str = 'data/shards/train'
  val_dir: str = None
  out_dir: str = 'runs/default'
  epochs: int = 10
  batch_size: int = 256
  lr: float = 1e-3
  weight_decay: float = 1e-4
  value_weight: float = 1.0
  grad_clip: float = 1.0
  warmup_fraction: float = 0.05
  seed: int = 0
  channels: int = 128
  blocks: int = 10
  resume: str = None
  device: str = None

class Meter:
  def __init__(self, value_weight=1.0):
    self.value_weight, self.sums, self.count = value_weight, {}, 0

  def add(self, logits, value, target_policy, target_value):
    top5 = logits.topk(5, dim=1).indices
    decided = target_value != 0
    batch = {
      'policy_loss': F.cross_entropy(logits, target_policy, reduction='sum').item(),
      'value_sq_error': ((value - target_value) ** 2).sum().item(),
      'baseline_sq_error': (target_value ** 2).sum().item(),
      'top1': (top5[:, 0] == target_policy).sum().item(),
      'top5': (top5 == target_policy[:, None]).any(dim=1).sum().item(),
      'decided': decided.sum().item(),
      'sign_hits': (torch.sign(value)[decided] == target_value[decided]).sum().item(),
    }
    for key, amount in batch.items():
      self.sums[key] = self.sums.get(key, 0.0) + amount
    self.count += len(target_policy)

  def summary(self):
    n, s = max(self.count, 1), self.sums
    policy_loss, value_loss = s.get('policy_loss', 0.0) / n, s.get('value_sq_error', 0.0) / n
    return {'samples': self.count, 'loss': policy_loss + self.value_weight * value_loss, 'policy_loss': policy_loss, 'value_loss': value_loss, 'top1': s.get('top1', 0.0) / n, 'top5': s.get('top5', 0.0) / n, 'value_baseline_mse': s.get('baseline_sq_error', 0.0) / n, 'value_sign_accuracy': s.get('sign_hits', 0.0) / max(s.get('decided', 0.0), 1)}

def lr_factor(step, total_steps, warmup_steps, floor=0.01):
  if step < warmup_steps:
    return (step + 1) / warmup_steps
  progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
  return max(floor, 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))

@torch.no_grad()
def evaluate(model, directory, batch_size, device, value_weight=1.0):
  was_training = model.training
  model.eval()
  meter = Meter(value_weight)
  for planes, policy, value in iter_batches(directory, batch_size, shuffle=False):
    logits, predicted = model(torch.from_numpy(planes).to(device))
    meter.add(logits, predicted, torch.from_numpy(policy).to(device), torch.from_numpy(value).to(device))
  model.train(was_training)
  return meter.summary()

def train(config):
  torch.manual_seed(config.seed)
  np.random.seed(config.seed)
  device = torch.device(config.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
  torch.backends.cudnn.benchmark = device.type == 'cuda'
  out_dir = Path(config.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  steps_per_epoch = len(ShardDataset(config.train_dir)) // config.batch_size
  if steps_per_epoch == 0:
    raise ValueError('training set is smaller than one batch')
  has_val = config.val_dir is not None and len(ShardDataset(config.val_dir)) > 0
  total_steps = steps_per_epoch * config.epochs
  warmup_steps = max(1, int(config.warmup_fraction * total_steps))

  state = torch.load(config.resume, map_location=device) if config.resume else None
  model_config = ModelConfig(**state['model_config']) if state else ModelConfig(channels=config.channels, blocks=config.blocks)
  model = ChessNet(model_config).to(device)
  optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
  scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, total_steps, warmup_steps))
  start_epoch, best = 0, math.inf
  if state:
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    start_epoch, best = state['epoch'], state['best']
  logger.info('%s parameters on %s, %d steps per epoch, starting at epoch %d', f'{count_parameters(model):,}', device, steps_per_epoch, start_epoch + 1)

  history = []
  for epoch in range(start_epoch, config.epochs):
    model.train()
    meter, started = Meter(config.value_weight), time.time()
    for planes, policy, value in iter_batches(config.train_dir, config.batch_size, shuffle=True, seed=config.seed + epoch, drop_last=True):
      x, target_policy, target_value = (torch.from_numpy(a).to(device) for a in (planes, policy, value))
      logits, predicted = model(x)
      loss = F.cross_entropy(logits, target_policy) + config.value_weight * F.mse_loss(predicted, target_value)
      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
      optimizer.step()
      scheduler.step()
      meter.add(logits.detach(), predicted.detach(), target_policy, target_value)

    record = {'epoch': epoch + 1, 'lr': scheduler.get_last_lr()[0], 'seconds': round(time.time() - started, 1), 'train': meter.summary()}
    if has_val:
      record['val'] = evaluate(model, config.val_dir, config.batch_size, device, config.value_weight)
    score = record['val']['loss'] if has_val else record['train']['loss']
    if score < best:
      best = score
      save_checkpoint(model, out_dir / 'best.pt', extra={'epoch': epoch + 1, 'score': score})
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'epoch': epoch + 1, 'best': best, 'model_config': asdict(model.config), 'train_config': asdict(config)}, out_dir / 'last.pt')
    with open(out_dir / 'metrics.jsonl', 'a') as log:
      log.write(json.dumps(record) + '\n')
    history.append(record)

    shown = record.get('val', record['train'])
    logger.info('epoch %d/%d | train loss %.3f | %s loss %.3f (policy %.3f, value %.3f) top1 %.1f%% top5 %.1f%% | value mse %.3f vs %.3f if always 0 | %.0fs', epoch + 1, config.epochs, record['train']['loss'], 'val' if has_val else 'train', shown['loss'], shown['policy_loss'], shown['value_loss'], 100 * shown['top1'], 100 * shown['top5'], shown['value_loss'], shown['value_baseline_mse'], record['seconds'])
  return history

def main():
  parser = argparse.ArgumentParser(description='Train the policy/value network on shard datasets built by trainer.build_shards')
  parser.add_argument('--data', required=True, help='folder containing train/ and val/ shard sets')
  parser.add_argument('--out', default='runs/default')
  parser.add_argument('--epochs', type=int, default=10)
  parser.add_argument('--batch-size', type=int, default=256)
  parser.add_argument('--lr', type=float, default=1e-3)
  parser.add_argument('--weight-decay', type=float, default=1e-4)
  parser.add_argument('--value-weight', type=float, default=1.0)
  parser.add_argument('--channels', type=int, default=128)
  parser.add_argument('--blocks', type=int, default=10)
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument('--resume')
  parser.add_argument('--device')
  args = parser.parse_args()
  logging.basicConfig(level=logging.INFO, format='%(message)s')
  data = Path(args.data)
  train(TrainConfig(train_dir=str(data / 'train'), val_dir=str(data / 'val') if (data / 'val').exists() else None, out_dir=args.out, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay, value_weight=args.value_weight, channels=args.channels, blocks=args.blocks, seed=args.seed, resume=args.resume, device=args.device))

if __name__ == '__main__':
  main()