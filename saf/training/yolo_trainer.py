"""Importable trainer class so Ultralytics can spawn distributed workers."""
import json
from pathlib import Path
import numpy as np
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.utils import RANK
from saf.training.policy import Plateau

class MaskAPTrainer(SegmentationTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.saf_policy = Plateau(5)
        self.saf_last_epoch = -1
        state = self.save_dir / 'plateau.json'
        if self.args.resume and state.exists():
            self.saf_policy.load_state_dict(json.loads(state.read_text()))
        self.add_callback('on_fit_epoch_end', self.update_plateau)

    def validate(self):
        prior = self.best_fitness
        metrics, _ = super().validate()
        key = 'metrics/mAP50-95(M)'
        if key not in metrics:
            raise RuntimeError(f'Missing mask AP metric: {list(metrics)}')
        fitness = float(metrics[key])
        self.best_fitness = max(prior or 0., fitness)
        return metrics, fitness

    def update_plateau(self, trainer):
        if self.epoch == self.saf_last_epoch or self.tloss is None or self.fitness is None:
            return
        self.saf_last_epoch = self.epoch
        loss = float(self.tloss.detach().sum().cpu())
        _, stop = self.saf_policy.update(float(self.fitness), loss)
        self.stop = self.stop or stop
        if RANK in {-1, 0}:
            (self.save_dir / 'plateau.json').write_text(json.dumps(self.saf_policy.state_dict(), indent=2))
