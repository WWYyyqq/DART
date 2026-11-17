"""Common in-memory telemetry, label-free windows and train-only normalization.

No method here serializes observations, graphs or raw datasets.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import dgl
import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class Incident:
    case_id: str
    session_id: str
    start: float
    end: float
    candidates: Tuple[int, ...]
    eligible: bool = True
    duration_known: bool = True


@dataclass
class Session:
    session_id: str
    split: str
    times: List[int]
    graphs: List
    features: torch.Tensor  # [time, node, feature]
    incidents: List[Incident] = field(default_factory=list)


@dataclass
class Telemetry:
    name: str
    nodes: List[str]
    bucket_seconds: int
    modalities: Dict[str, List[int]]
    sessions: List[Session]
    presence_indices: Tuple[int, ...] = ()
    audit: dict = field(default_factory=dict)

    def validate(self):
        if not self.sessions or len(set(self.nodes)) != len(self.nodes):
            raise ValueError('nonempty data and unique node names are required')
        names = set()
        width = self.sessions[0].features.shape[-1]
        indices = sum([self.modalities[k] for k in ('metric', 'trace', 'log')], [])
        if sorted(indices) != list(range(width)):
            raise ValueError('modalities must partition the actual feature columns')
        for s in self.sessions:
            if s.session_id in names or s.split not in {'train', 'validation', 'test'}:
                raise ValueError('sessions must be unique and assigned to exactly one split')
            names.add(s.session_id)
            if len(s.times) != len(s.graphs) or tuple(s.features.shape) != (len(s.times), len(self.nodes), width):
                raise ValueError('unaligned graph/feature/time sequence')
            if any(b - a != self.bucket_seconds for a, b in zip(s.times, s.times[1:])):
                raise ValueError('non-contiguous session; split it before constructing windows')
            if any(g.num_nodes() != len(self.nodes) for g in s.graphs):
                raise ValueError('graph node count differs from feature node count')
            if not torch.isfinite(s.features).all():
                raise ValueError('nonfinite source observations')
            for event in s.incidents:
                if event.session_id != s.session_id or event.start >= event.end or not event.candidates:
                    raise ValueError('invalid incident mapping')
                if min(event.candidates) < 0 or max(event.candidates) >= len(self.nodes):
                    raise ValueError('incident candidate outside vocabulary')
        return self


def overlaps(start, end, event, guard=0):
    return start < event.end + guard and event.start - guard < end


def label_window(session, start, end, guard=0):
    active = [e for e in session.incidents if overlaps(start, end, e)]
    if any(not e.eligible for e in active):
        return None, ()  # Excluded original events are never treated as normal.
    if len(active) > 1:
        return None, ()  # Do not invent a single-root label for concurrent faults.
    if active:
        return 1, active[0].candidates
    if any(overlaps(start, end, e, guard) for e in session.incidents):
        return None, ()
    return 0, ()


@dataclass
class Normalizer:
    mean: torch.Tensor
    scale: torch.Tensor
    presence_indices: Tuple[int, ...]
    training_buckets: int

    @classmethod
    def fit(cls, data, guard=0):
        shape = tuple(data.sessions[0].features.shape[1:])
        total, squared = torch.zeros(shape, dtype=torch.float64), torch.zeros(shape, dtype=torch.float64)
        count = 0
        for s in data.sessions:
            if s.split != 'train':
                continue
            for i, time in enumerate(s.times):
                if any(overlaps(time, time + data.bucket_seconds, e, guard) for e in s.incidents):
                    continue
                x = s.features[i].double()
                total += x
                squared += x * x
                count += 1
        if count < 2:
            raise ValueError('at least two clean training buckets are required')
        mean = total / count
        scale = (squared / count - mean.square()).clamp_min(0).sqrt()
        scale = torch.where(scale < 1e-6, torch.ones_like(scale), scale)
        for j in data.presence_indices:
            mean[:, j], scale[:, j] = 0, 1
        return cls(mean.float(), scale.float(), data.presence_indices, count)

    def transform(self, x):
        result = (x - self.mean) / self.scale
        if not torch.isfinite(result).all():
            raise ValueError('nonfinite normalized features')
        return result

    def state_dict(self):
        return {'mean': self.mean, 'scale': self.scale,
                'presence_indices': self.presence_indices, 'training_buckets': self.training_buckets}


class WindowDataset(Dataset):
    """One window index references original buckets for both modules."""
    def __init__(self, data, normalizer, steps, split, labels=(0, 1), guard=0,
                 label_scope='last_bucket', clean_normal=False):
        if steps < 2:
            raise ValueError('need at least two time steps')
        self.data, self.normalizer, self.steps = data, normalizer, steps
        self.rows = []
        for session in data.sessions:
            if session.split != split:
                continue
            for stop in range(steps, len(session.times) + 1):
                start, end = session.times[stop - steps], session.times[stop - 1] + data.bucket_seconds
                if label_scope not in {'window', 'last_bucket'}:
                    raise ValueError('invalid label scope')
                label_start = start if label_scope == 'window' else end - data.bucket_seconds
                label, candidates = label_window(session, label_start, end, guard)
                context_events = [e for e in session.incidents if overlaps(start, end, e)]
                if (any(not e.eligible for e in context_events) or len(context_events) > 1
                        or (clean_normal and label == 0 and context_events)):
                    label, candidates = None, ()
                if labels is None or label in labels:
                    self.rows.append((session, stop, label, candidates))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        s, stop, label, candidates = self.rows[index]
        start = stop - self.steps
        bag = torch.zeros(len(self.data.nodes))
        if candidates:
            bag[list(candidates)] = 1
        return {'graphs': s.graphs[start:stop],
                'features': self.normalizer.transform(s.features[start:stop]),
                'label': -1 if label is None else label, 'root_label': bag,
                'session_id': s.session_id,
                'start': s.times[start], 'end': s.times[stop - 1] + self.data.bucket_seconds,
                'sample_id': f'{s.session_id}:{s.times[stop - 1]}:{self.steps}'}


def collate_windows(rows):
    if not rows:
        raise ValueError('cannot batch empty windows')
    return {'graphs': [dgl.batch([r['graphs'][t] for r in rows]) for t in range(len(rows[0]['graphs']))],
            'features': torch.stack([r['features'] for r in rows]),
            'labels': torch.tensor([r['label'] for r in rows]),
            'root_labels': torch.stack([r['root_label'] for r in rows]),
            'metadata': [{k: r[k] for k in ('session_id', 'start', 'end', 'sample_id')} for r in rows]}
