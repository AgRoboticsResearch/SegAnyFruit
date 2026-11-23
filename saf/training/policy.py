"""Stop only after both validation AP and training loss fail to improve."""
from dataclasses import dataclass, asdict
import math

@dataclass
class Plateau:
    patience: int = 5
    best_ap: float = -math.inf
    best_loss: float = math.inf
    ap_stale: int = 0
    loss_stale: int = 0

    def update(self, ap, loss):
        if not (math.isfinite(ap) and math.isfinite(loss)):
            raise ValueError('Non-finite validation AP or training loss.')
        improved = ap > self.best_ap
        self.ap_stale = 0 if improved else self.ap_stale + 1
        self.loss_stale = 0 if loss < self.best_loss else self.loss_stale + 1
        self.best_ap = max(ap, self.best_ap)
        self.best_loss = min(loss, self.best_loss)
        return improved, self.ap_stale >= self.patience and self.loss_stale >= self.patience

    def state_dict(self):
        return asdict(self)

    def load_state_dict(self, state):
        for key, value in state.items():
            setattr(self, key, value)
