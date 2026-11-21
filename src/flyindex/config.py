from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get('FLYINDEX_ROOT', Path(__file__).resolve().parents[2])).resolve()

@dataclass(frozen=True)
class Config:
    rows: int = 300_000
    max_indexes: int = 3
    budget_mb: float = 32.0
    train_contexts: int = 256
    validation_contexts: int = 64
    test_contexts: int = 64
    ood_contexts: int = 64
    seeds: tuple[int, ...] = (11, 23, 47)
    steps: int = 30_000
    brain_ms: int = 80
    dt_ms: float = 1.0
    sensor_neurons: int = 2048
    readout_neurons: int = 512
    brain_seed: int = 730
    physical_contexts: int = 6
    physical_repeats: int = 5
    storage_penalty: float = 0.02
    write_penalty: float = 0.25
    port: int = 55432

    def dump(self):
        return asdict(self)

    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.dump(), sort_keys=True).encode()).hexdigest()[:16]

def directories():
    for name in ('.tmp', '.cache', '.runtime', 'data', 'artifacts', 'artifacts/cache', 'artifacts/models'):
        (ROOT/name).mkdir(parents=True, exist_ok=True)
    os.environ['TEMP'] = os.environ['TMP'] = str(ROOT/'.tmp')
    os.environ['MPLCONFIGDIR'] = str(ROOT/'.cache/matplotlib')

def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix+'.tmp')
    part.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    part.replace(path)
