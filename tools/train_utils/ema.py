"""
Per-iteration exponential moving average of the model weights (OPTIMIZATION.EMA).

    OPTIMIZATION:
        EMA:
            ENABLED: True
            DECAY: 0.999      # asymptotic decay
            TAU: 2000         # warm-up: d_t = DECAY * (1 - exp(-t / TAU)), t = number of EMA updates (YOLOv5 style)

All floating-point entries of the state_dict (parameters and BN running stats) are averaged; integer buffers
(num_batches_tracked) are copied. Only rank 0 keeps an EMA copy (it is the only rank that saves checkpoints).
The EMA weights are written to <output>/ckpt_ema/checkpoint_epoch_N.pth with the usual 'model_state' key, so
test.py --ckpt / --ckpt_dir, test_all.py and post_replay.py load them without any change.
"""
import math

import torch


def unwrap(model):
    return model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model


class ModelEMA(object):
    def __init__(self, model, decay=0.999, tau=2000, updates=0):
        self.decay = decay
        self.tau = tau
        self.updates = updates
        self.state = {k: v.detach().clone() for k, v in unwrap(model).state_dict().items()}

    def cur_decay(self):
        if not self.tau or self.tau <= 0:
            return self.decay
        return self.decay * (1 - math.exp(-self.updates / self.tau))

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.cur_decay()
        for k, v in unwrap(model).state_dict().items():
            e = self.state[k]
            if e.dtype.is_floating_point:
                e.mul_(d).add_(v.detach(), alpha=1 - d)
            else:
                e.copy_(v)

    def state_dict_cpu(self):
        return {k: v.cpu() for k, v in self.state.items()}

    def load(self, model_state, updates):
        for k, v in model_state.items():
            if k in self.state:
                self.state[k].copy_(v.to(self.state[k].device))
        self.updates = updates


def build_ema(model, optim_cfg, rank, logger=None):
    ema_cfg = optim_cfg.get('EMA', None)
    if ema_cfg is None or not ema_cfg.get('ENABLED', False) or rank != 0:
        return None
    ema = ModelEMA(model, decay=ema_cfg.get('DECAY', 0.999), tau=ema_cfg.get('TAU', 2000))
    if logger is not None:
        logger.info('Model EMA enabled: DECAY=%s TAU=%s' % (ema.decay, ema.tau))
    return ema
