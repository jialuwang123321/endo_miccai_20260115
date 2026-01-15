import math
import torch
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

class ChainedScheduler:
    """
    兼容 trainer.py 的自定义调度器接口（同名同参数），内部用 PyTorch 官方 CosineAnnealingWarmRestarts。
    你当前 trainer.py 里 warmup_steps=0，所以这里的 warmup 逻辑默认不会生效，也不会影响训练。
    """
    def __init__(self,
                 optimizer,
                 T_0: int,
                 T_mul: int = 1,
                 eta_min: float = 0.0,
                 last_epoch: int = -1,
                 max_lr: float = None,
                 warmup_steps: int = 0,
                 gamma: float = 1.0):

        self.optimizer = optimizer
        self.T_0 = int(T_0)
        self.T_mul = int(T_mul)
        self.eta_min = float(eta_min)
        self.last_epoch = int(last_epoch)
        self.max_lr = max_lr
        self.warmup_steps = int(warmup_steps)
        self.gamma = float(gamma)

        # 如果传了 max_lr，就把 optimizer 初始 lr 设成它（trainer.py 传的是 self.opt.lr[0]）
        if self.max_lr is not None:
            for pg in self.optimizer.param_groups:
                pg["lr"] = float(self.max_lr)

        # 余弦重启
        self._sched = CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=self.T_0,
            T_mult=self.T_mul,
            eta_min=self.eta_min,
            last_epoch=self.last_epoch
        )

        self._epoch = 0

    def step(self):
        # trainer.py 每个 epoch 调一次 step()，所以这里按 epoch 来推进
        self._epoch += 1
        # gamma：可选地让每个 epoch 的“最高 lr”衰减（简单实现）
        if self.gamma is not None and self.gamma != 1.0 and self.max_lr is not None:
            decayed = float(self.max_lr) * (self.gamma ** self._epoch)
            for pg in self.optimizer.param_groups:
                # 保证不会低于 eta_min
                pg["lr"] = max(decayed, self.eta_min)

        self._sched.step()

    def get_last_lr(self):
        try:
            return self._sched.get_last_lr()
        except Exception:
            return [pg["lr"] for pg in self.optimizer.param_groups]
