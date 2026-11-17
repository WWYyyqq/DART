"""Two-stage alarm routing. Runtime deliberately has no fault-label input.

Intervals are [start, end), epoch seconds in one verified time base. A bucket
is readable only when its end is no later than the diagnosis cutoff.
"""
from dataclasses import dataclass
from math import isfinite
from typing import Any, Callable, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Bucket:
    session_id: str
    start: float
    end: float
    payload: Any = None


@dataclass(frozen=True)
class Decision:
    sample_id: str
    session_id: str
    start: float
    end: float
    available_at: float
    score: float


@dataclass(frozen=True)
class Diagnosis:
    sample_id: str
    session_id: str
    alarm_at: float
    diagnosis_at: float  # Replay observation cutoff; excludes compute/ingestion latency.
    status: str
    bucket_ends: Tuple[float, ...] = ()
    ranking: Tuple[str, ...] = ()


def causal_history(buckets: Sequence[Bucket], session_id: str, cutoff: float,
                   steps: int, interval: float) -> List[Bucket]:
    if steps < 1 or not isfinite(interval) or interval <= 0 or not isfinite(cutoff):
        raise ValueError('positive steps/interval and finite cutoff are required')
    selected = sorted((b for b in buckets if b.session_id == session_id and b.end <= cutoff),
                      key=lambda b: b.end)
    selected = selected[-steps:]
    if len(selected) < steps:
        return []
    if any(abs(b.end - b.start - interval) > 1e-6 for b in selected):
        raise ValueError('bucket duration differs from configured interval')
    if any(abs(b.start - a.end) > 1e-6 for a, b in zip(selected, selected[1:])):
        return []
    # A very old contiguous segment is not valid current evidence.
    if cutoff - selected[-1].end >= interval - 1e-6:
        return []
    return selected


def route_alarms(decisions: Sequence[Decision], buckets: Sequence[Bucket], threshold: float,
                 rank: Callable[[Sequence[Bucket]], Sequence[str]], steps: int,
                 interval: float, wait_steps: int = 0, cooldown_seconds: float = 0) -> List[Diagnosis]:
    """Replay observed decisions; optionally charge explicit waiting time.

    Waiting is measured in complete buckets after the alarm: if an alarm arrives
    partway through a bucket, wait_steps=1 ends at that bucket's end. No missing
    history is padded and no nearest future sample is substituted.
    """
    if (not isfinite(threshold) or steps < 1 or not isfinite(interval) or interval <= 0
            or wait_steps < 0 or not isfinite(cooldown_seconds) or cooldown_seconds < 0):
        raise ValueError('invalid routing parameters')
    seen, last_alarm, result = set(), {}, []
    bucket_keys = set()
    for b in buckets:
        if (not all(isfinite(x) for x in (b.start, b.end)) or b.start >= b.end
                or abs(b.end - b.start - interval) > 1e-6):
            raise ValueError('invalid bucket interval')
        key = (b.session_id, b.start)
        if key in bucket_keys:
            raise ValueError('duplicate bucket in session')
        bucket_keys.add(key)
    for d in sorted(decisions, key=lambda d: (d.available_at, d.sample_id)):
        if d.sample_id in seen:
            raise ValueError('duplicate detector sample_id')
        seen.add(d.sample_id)
        if (not all(isfinite(x) for x in (d.start, d.end, d.available_at, d.score))
                or not d.start < d.end <= d.available_at):
            raise ValueError('a decision cannot precede the end of its observations')
        if d.score < threshold:
            continue
        previous = last_alarm.get(d.session_id)
        if previous is not None and d.available_at - previous < cooldown_seconds:
            continue
        last_alarm[d.session_id] = d.available_at
        cutoff = d.available_at
        if wait_steps:
            future_ends = sorted(b.end for b in buckets
                                 if b.session_id == d.session_id and b.end > cutoff)
            if len(future_ends) < wait_steps:
                result.append(Diagnosis(d.sample_id, d.session_id, d.available_at,
                                        cutoff, 'insufficient_future_observation'))
                continue
            cutoff = future_ends[wait_steps - 1]
            # A gap must not turn a one-step wait into a jump to a later session.
            if cutoff - d.available_at > wait_steps * interval + 1e-6:
                result.append(Diagnosis(d.sample_id, d.session_id, d.available_at,
                                        cutoff, 'observation_gap'))
                continue
        window = causal_history(buckets, d.session_id, cutoff, steps, interval)
        if not window:
            result.append(Diagnosis(d.sample_id, d.session_id, d.available_at,
                                    cutoff, 'insufficient_history'))
            continue
        ranking = tuple(rank(window))
        if not ranking or len(set(ranking)) != len(ranking):
            raise ValueError('ranker must return unique candidate names')
        result.append(Diagnosis(d.sample_id, d.session_id, d.available_at, cutoff,
                                'ok', tuple(b.end for b in window), ranking))
    return result


@dataclass(frozen=True)
class Fault:
    case_id: str
    session_id: str
    start: float
    end: float
    candidates: Tuple[str, ...]


def evaluate_first_alarm(faults: Sequence[Fault], diagnoses: Sequence[Diagnosis], ks=(1, 3, 5)):
    """Offline only. Count all faults; use the first emitted alarm per fault.

    Alarms match when their arrival is in [fault.start, fault.end). Waiting may
    finish later and is charged in diagnosis delay. Overlapping fault intervals
    within a session are rejected because attribution would be ambiguous.
    """
    case_ids = set()
    for f in faults:
        if (f.case_id in case_ids or not isfinite(f.start) or not isfinite(f.end)
                or f.start >= f.end or not f.candidates):
            raise ValueError('invalid or duplicate fault case')
        case_ids.add(f.case_id)
    for i, a in enumerate(faults):
        for b in faults[i + 1:]:
            if a.session_id == b.session_id and max(a.start, b.start) < min(a.end, b.end):
                raise ValueError('overlapping faults need a separately declared matching policy')
    alarms = sorted(diagnoses, key=lambda d: (d.alarm_at, d.sample_id))
    hits = {k: 0 for k in ks}
    detected = diagnosed = 0
    alarm_delays, diagnosis_delays = [], []
    for fault in faults:
        matches = [d for d in alarms if d.session_id == fault.session_id
                   and fault.start <= d.alarm_at < fault.end]
        if not matches:
            continue
        first = matches[0]
        detected += 1
        alarm_delays.append(first.alarm_at - fault.start)
        if first.status != 'ok':
            continue
        diagnosed += 1
        diagnosis_delays.append(first.diagnosis_at - fault.start)
        for k in ks:
            hits[k] += bool(set(first.ranking[:k]).intersection(fault.candidates))
    unmatched = sum(not any(f.session_id == d.session_id and f.start <= d.alarm_at < f.end
                            for f in faults) for d in alarms)
    mean = lambda values: sum(values) / len(values) if values else None
    return {
        'fault_count': len(faults), 'detected_fault_count': detected,
        'first_alarm_diagnosed_fault_count': diagnosed,
        'detection_recall': detected / len(faults) if faults else None,
        'e2e_success': {str(k): hits[k] / len(faults) if faults else None for k in ks},
        'conditional_topk_among_detected': {str(k): hits[k] / detected if detected else None for k in ks},
        'conditional_topk_among_diagnosed': {str(k): hits[k] / diagnosed if diagnosed else None for k in ks},
        'first_alarm_delay_mean_seconds': mean(alarm_delays),
        'first_diagnosis_observation_delay_mean_seconds': mean(diagnosis_delays),
        'latency_scope': 'observation time only; excludes ingestion and computation',
        'emitted_alarm_count': len(alarms), 'unmatched_alarm_count': unmatched,
        'diagnosis_status_counts': {s: sum(d.status == s for d in alarms)
                                    for s in sorted({d.status for d in alarms})},
    }
