import argparse, json, logging, math, time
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
  val_dir: str | None = None
  out_dir: str = 'runs/default'
  epochs: int = 10
  batch_size: int = 256
  lr: float = 1e-3
  weight_decay: float = 1e-4
  value_weight: float = 1.0
  grad_clip: float = 1.0
  warmup_fraction: float = 0.05
  seed: int = 0
  log_every: int = 500
  steps_per_epoch: int | None = None
  amp: bool = False
  channels: int = 128
  blocks: int = 10
  resume: str | None = None
  device: str | None = None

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

def make_scaler(enabled):
  if hasattr(torch.amp, 'GradScaler'):
    return torch.amp.GradScaler('cuda', enabled=enabled)
  return torch.cuda.amp.GradScaler(enabled=enabled)

@torch.no_grad()
def evaluate(model, directory, batch_size, device, value_weight=1.0, amp=False):
  was_training = model.training
  model.eval()
  meter = Meter(value_weight)

  for planes, policy, value in iter_batches(directory, batch_size, shuffle=False):
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
      logits, predicted = model(torch.from_numpy(planes).to(device))
    meter.add(logits.float(), predicted.float(), torch.from_numpy(policy).to(device), torch.from_numpy(value).to(device))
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

  if config.steps_per_epoch:
    steps_per_epoch = min(steps_per_epoch, config.steps_per_epoch)
  use_amp = config.amp and device.type == 'cuda'

  if config.amp and not use_amp:
    logger.warning('--amp needs a CUDA GPU, continuing in full precision')
  scaler = make_scaler(use_amp)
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
    if use_amp and state.get('scaler'):
      scaler.load_state_dict(state['scaler'])
  logger.info('%s parameters on %s%s, %d steps per epoch, starting at epoch %d', f'{count_parameters(model):,}', device, ' with fp16 mixed precision' if use_amp else '', steps_per_epoch, start_epoch + 1)

  history = []

  for epoch in range(start_epoch, config.epochs):
    model.train()
    meter, started = Meter(config.value_weight), time.time()
    for step, (planes, policy, value) in enumerate(iter_batches(config.train_dir, config.batch_size, shuffle=True, seed=config.seed + epoch, drop_last=True), start=1):
      x, target_policy, target_value = (torch.from_numpy(a).to(device) for a in (planes, policy, value))

      with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        logits, predicted = model(x)

      logits, predicted = logits.float(), predicted.float()
      loss = F.cross_entropy(logits, target_policy) + config.value_weight * F.mse_loss(predicted, target_value)
      optimizer.zero_grad(set_to_none=True)
      scaler.scale(loss).backward()
      scaler.unscale_(optimizer)

      torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
      scaler.step(optimizer)
      scaler.update()
      scheduler.step()
      meter.add(logits.detach(), predicted.detach(), target_policy, target_value)

      if config.log_every and (step == min(100, config.log_every, steps_per_epoch) or step % config.log_every == 0):
        elapsed = time.time() - started
        logger.info('  epoch %d step %d/%d | loss %.3f | %.0f positions/s | about %.0fs left in this epoch', epoch + 1, step, steps_per_epoch, loss.item(), step * config.batch_size / elapsed, elapsed / step * (steps_per_epoch - step))
      if step >= steps_per_epoch:
        break

    record = {'epoch': epoch + 1, 'lr': scheduler.get_last_lr()[0], 'seconds': round(time.time() - started, 1), 'train': meter.summary()}
    if has_val:
      record['val'] = evaluate(model, config.val_dir, config.batch_size, device, config.value_weight, use_amp)
    score = record['val']['loss'] if has_val else record['train']['loss']

    if score < best:
      best = score
      save_checkpoint(model, out_dir / 'best.pt', extra={'epoch': epoch + 1, 'score': score})

    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(), 'epoch': epoch + 1, 'best': best, 'model_config': asdict(model.config), 'train_config': asdict(config)}, out_dir / 'last.pt')
    with open(out_dir / 'metrics.jsonl', 'a') as log:
      log.write(json.dumps(record) + '\n')
    history.append(record)

    shown = record.get('val', record['train'])
    logger.info('epoch %d/%d | train loss %.3f | %s loss %.3f (policy %.3f, value %.3f) top1 %.1f%% top5 %.1f%% | value mse %.3f vs %.3f if always 0 | %.0fs',
                epoch + 1, config.epochs, record['train']['loss'], 'val' if has_val else 'train', shown['loss'], shown['policy_loss'], shown['value_loss'],
                100 * shown['top1'], 100 * shown['top5'], shown['value_loss'], shown['value_baseline_mse'], record['seconds'])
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
  parser.add_argument('--log-every', type=int, default=500, help='print progress every N steps (0 turns it off)')
  parser.add_argument('--steps-per-epoch', type=int, help='cap each epoch at this many steps, for more frequent validation and checkpoints on very large datasets')
  parser.add_argument('--amp', action='store_true', help='fp16 mixed precision on a CUDA GPU (ignored on CPU)')
  parser.add_argument('--resume')
  parser.add_argument('--device')
  args = parser.parse_args()
  logging.basicConfig(level=logging.INFO, format='%(message)s')
  data = Path(args.data)
  train(TrainConfig(train_dir=str(data / 'train'), val_dir=str(data / 'val') if (data / 'val').exists() else None, out_dir=args.out, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay, value_weight=args.value_weight, channels=args.channels, blocks=args.blocks, seed=args.seed, log_every=args.log_every, steps_per_epoch=args.steps_per_epoch, amp=args.amp, resume=args.resume, device=args.device))

if __name__ == '__main__':
  main()