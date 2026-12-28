# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Match unnamed target candidates of a model to the surveyed control points by their arrangement.

The model has any scale, position and orientation. Triples with the same side ratios give a similarity (seven parameters,
never mirrored); every other point then has to fall on a candidate too. A solution is judged by how many solutions as good
as this one chance alone would give among the candidates that are at least as target-like. Three points hardly check
themselves, so such a solution is never called safe without further knowledge.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any, NamedTuple

import numpy as np

MAX_CANDIDATES = 90
MAX_SURVEY_TRIPLES = 120
MAX_HYPOTHESES = 60000
SAFE_LOG_CHANCE = -3.0  # fewer than one chance solution in a thousand
SAFE_LEAD = 3.0  # and a thousand times less likely by chance than the next different solution
WEAK_LOG_CHANCE = 1.0  # above, a solution is no better than guessing
EXTENSION_SCORE = 0.6
MIN_SPREAD_RATIO = 0.05  # triangle height to longest side; flatter triples do not fix the rotation


class Prior(NamedTuple):
    """What coordinates of the cameras already say; the model is then metric with z up."""

    scale: float = 0.03
    angle_deg: float = 4.0
    shift_m: float = 25.0  # horizontal


class Solution(NamedTuple):
    matrix: np.ndarray  # model -> survey, [sR | t]
    pairs: dict[str, int]  # control point -> candidate
    residuals: dict[str, float]  # metres
    log_chance: float  # log10 of the number of equally good solutions by chance
    safe: bool
    missing: list[str]  # not found although several photos show the place


def tolerance_m(survey: np.ndarray) -> float:
    """How far a point may be off: a model without coordinates bends by a few decimetres over a large site."""
    return max(0.15, 0.003 * float(np.linalg.norm(np.ptp(survey, axis=0))))


def match_points(
    survey: dict[str, np.ndarray], candidates: np.ndarray, scores: np.ndarray, cameras: np.ndarray, up: np.ndarray,
    *, prior: Prior | None = None, visible: Any = None, limit: int = 5,
) -> list[Solution]:
    """Different solutions, best first. ``candidates`` are sorted by falling ``scores``; ``up`` is the rough vertical of the model.

    ``survey`` is metric with z up. ``visible(xyz)`` counts the photos that show a model position.
    """
    names = list(survey)
    points = np.asarray([survey[name] for name in names], dtype=float)
    candidates = np.asarray(candidates, dtype=float)[:MAX_CANDIDATES]
    if len(points) < 3 or len(candidates) < 3:
        return []
    offset, middle = points.mean(axis=0), candidates.mean(axis=0)
    points, candidates, cameras = points - offset, candidates - middle, np.asarray(cameras, dtype=float) - middle
    tolerance = tolerance_m(points)
    fits = _hypotheses(points, candidates, tolerance)
    if not len(fits[0]):
        return []
    scales, rotations, shifts = fits
    keep = _plausible(scales, rotations, shifts, points, cameras, up, prior, middle, offset)
    scales, rotations, shifts = scales[keep], rotations[keep], shifts[keep]
    if not len(scales):
        return []
    counts = _count(scales, rotations, shifts, points, candidates, scores, tolerance)
    solutions: list[Solution] = []
    seen: set[tuple] = set()
    for index in np.argsort(-counts, kind="stable")[:600]:
        refined = _refine(scales[index], rotations[index], shifts[index], points, candidates, tolerance)
        if refined is None:
            continue
        scale, rotation, shift, pairs, residuals = refined
        key = tuple(sorted(pairs.items()))
        if key in seen or not _plausible(
            np.asarray([scale]), rotation[None], shift[None], points, cameras, up, prior, middle, offset,
        )[0]:
            continue
        seen.add(key)
        missing = []
        if visible is not None:
            for position in range(len(points)):
                if position not in pairs and visible((points[position] - shift) @ rotation / scale + middle) >= 5:
                    missing.append(names[position])
        chance = _log_chance(pairs, residuals, points, candidates, scale, rotation, up, prior, tolerance) + 0.3 * len(missing)
        linear = scale * rotation
        solutions.append(Solution(
            np.column_stack((linear, shift + offset - linear @ middle)), {names[a]: b for a, b in pairs.items()},
            {names[a]: float(value) for a, value in residuals.items()}, chance, False, missing,
        ))
    solutions.sort(key=lambda item: item.log_chance)
    different: list[Solution] = []
    everything = points + offset
    for item in solutions:
        if item.log_chance > WEAK_LOG_CHANCE and different:
            break
        if all(_distance(item, other, everything) > 3.0 * tolerance for other in different):
            different.append(item)
        if len(different) >= limit:
            break
    if not different:
        return []
    different = [_extended(item, survey, candidates + middle, scores, tolerance) for item in different]
    best = different[0]
    lead = (different[1].log_chance if len(different) > 1 else math.inf) - best.log_chance
    enough = len(best.pairs) >= (3 if prior else 4)
    # Most of the points that can be seen must have been found.
    safe = enough and best.log_chance <= SAFE_LOG_CHANCE and lead >= SAFE_LEAD and len(best.missing) <= len(best.pairs)
    return [best._replace(safe=safe), *different[1:]]


def _extended(item: Solution, survey: dict[str, np.ndarray], candidates: np.ndarray, scores: np.ndarray, tolerance: float) -> Solution:
    """Add targets a little farther off (the edge of a model without coordinates is bent) when nothing else could be meant."""
    linear, shift = item.matrix[:, :3], item.matrix[:, 3]
    placed = candidates @ linear.T + shift
    scores = np.asarray(scores, dtype=float)[:len(candidates)]
    level = max(EXTENSION_SCORE, 0.8 * float(np.median([scores[index] for index in item.pairs.values()])))
    pairs, residuals = dict(item.pairs), dict(item.residuals)
    for name, target in survey.items():
        if name in pairs:
            continue
        distance = np.linalg.norm(placed - target, axis=1)
        near = np.flatnonzero((distance <= 4.0 * tolerance) & (scores >= level))
        if len(near) == 1 and int(near[0]) not in pairs.values():
            pairs[name], residuals[name] = int(near[0]), float(distance[near[0]])
    if len(pairs) == len(item.pairs):
        return item
    return item._replace(pairs=pairs, residuals=residuals, missing=[name for name in item.missing if name not in pairs])


def _distance(first: Solution, second: Solution, survey: np.ndarray) -> float:
    """How far two solutions put the control points apart (largest, metres)."""
    linear, shift = first.matrix[:, :3], first.matrix[:, 3]
    model = np.linalg.solve(linear, (survey - shift).T).T
    return float(np.max(np.linalg.norm(model @ second.matrix[:, :3].T + second.matrix[:, 3] - survey, axis=1)))


def _hypotheses(points: np.ndarray, candidates: np.ndarray, tolerance: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Similarities candidates -> survey of all triples with the same side ratios."""
    from scipy.spatial import cKDTree

    distance = np.linalg.norm(candidates[:, None] - candidates[None], axis=2)
    first, second, third = (axis.ravel() for axis in np.meshgrid(*(np.arange(len(candidates)),) * 3, indexing="ij"))
    longest, left, right = distance[first, second], distance[second, third], distance[third, first]
    valid = (longest >= left * 0.98) & (longest >= right * 0.98) & (left > 0) & (right > 0) & (first != second)
    first, second, third = first[valid], second[valid], third[valid]
    ratios = np.column_stack((left[valid] / longest[valid], right[valid] / longest[valid]))
    tree = cKDTree(ratios)
    triples = []
    for triple in combinations(range(len(points)), 3):
        sides = [(np.linalg.norm(points[a] - points[b]), a, b, c) for a, b, c in (
            (triple[0], triple[1], triple[2]), (triple[1], triple[2], triple[0]), (triple[2], triple[0], triple[1]))]
        length, a, b, c = max(sides)
        height = np.linalg.norm(np.cross(points[b] - points[a], points[c] - points[a])) / max(length, 1e-9)
        if height > max(MIN_SPREAD_RATIO * length, 2.0 * tolerance):
            triples.append((height * length, length, a, b, c))
    triples.sort(reverse=True)
    if len(triples) > MAX_SURVEY_TRIPLES:
        # The largest ones fit best, but they share few points: when those are not found, others must stand in.
        steps = np.unique(np.linspace(0, len(triples) - 1, MAX_SURVEY_TRIPLES).astype(int))
        triples = [triples[step] for step in steps]
    sources, targets = [], []
    for _, length, a, b, c in triples:
        wanted = [np.linalg.norm(points[b] - points[c]) / length, np.linalg.norm(points[c] - points[a]) / length]
        hits = tree.query_ball_point(wanted, min(0.03, 2.0 * tolerance / length))
        if hits:
            hits = np.asarray(hits)
            sources.append(np.stack((first[hits], second[hits], third[hits]), axis=1))
            targets.append(np.repeat([[a, b, c]], len(hits), axis=0))
    if not sources:
        return np.zeros(0), np.zeros((0, 3, 3)), np.zeros((0, 3))
    source, target = np.concatenate(sources), np.concatenate(targets)
    if len(source) > MAX_HYPOTHESES:
        # candidates are sorted by quality: the triples of the most target-like ones first
        best = np.argsort(source.sum(axis=1), kind="stable")[:MAX_HYPOTHESES]
        source, target = source[best], target[best]
    return _similarities(candidates[source], points[target])


def _similarities(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Proper similarities (no mirroring) source -> target for stacks of point sets (N, K, 3)."""
    source_mean, target_mean = source.mean(axis=1), target.mean(axis=1)
    a, b = source - source_mean[:, None], target - target_mean[:, None]
    left, singular, right = np.linalg.svd(np.einsum("nki,nkj->nij", b, a))
    sign = np.sign(np.linalg.det(left @ right))
    left[:, :, 2] *= sign[:, None]
    singular[:, 2] *= sign
    rotation = left @ right
    scale = singular.sum(axis=1) / np.maximum((a ** 2).sum(axis=(1, 2)), 1e-300)
    return scale, rotation, target_mean - scale[:, None] * np.einsum("nij,nj->ni", rotation, source_mean)


def _plausible(
    scales: np.ndarray, rotations: np.ndarray, shifts: np.ndarray, points: np.ndarray, cameras: np.ndarray, up: np.ndarray,
    prior: Prior | None, middle: np.ndarray, offset: np.ndarray,
) -> np.ndarray:
    """Cameras fly above the points and look down; this also rules out the solution turned upside down."""
    middle_camera = np.median(cameras, axis=0)
    height = scales * (rotations[:, 2] @ middle_camera) + shifts[:, 2]
    keep = (height > 2.0) & (height < 500.0) & (rotations[:, 2] @ up > 0.7)
    if prior is not None:
        # model and survey have the same axes: rotation about identity, scale about one
        cosine = (np.trace(rotations, axis1=1, axis2=2) - 1.0) / 2.0
        moved = scales[:, None] * np.einsum("nij,j->ni", rotations, middle_camera) + shifts + offset - (middle_camera + middle)
        keep &= (np.abs(np.log(scales)) < prior.scale) & (cosine > math.cos(math.radians(prior.angle_deg)))
        keep &= np.linalg.norm(moved[:, :2], axis=1) < prior.shift_m
    return keep


def _count(
    scales: np.ndarray, rotations: np.ndarray, shifts: np.ndarray, points: np.ndarray, candidates: np.ndarray, scores: np.ndarray,
    tolerance: float,
) -> np.ndarray:
    """Matched points of every hypothesis, target-like candidates and small residuals counting a little more."""
    from scipy.spatial import cKDTree

    tree = cKDTree(candidates)
    scores = np.asarray(scores, dtype=float)[:len(candidates)]
    placed = np.einsum("nki,nij->nkj", points[None] - shifts[:, None], rotations) / scales[:, None, None]
    distance, nearest = tree.query(placed)
    distance = distance * scales[:, None]
    hit = distance <= tolerance
    return (hit * (1.0 + scores[nearest] - 0.3 * distance / tolerance)).sum(axis=1)


def _refine(
    scale: float, rotation: np.ndarray, shift: np.ndarray, points: np.ndarray, candidates: np.ndarray, tolerance: float,
) -> tuple[float, np.ndarray, np.ndarray, dict[int, int], dict[int, float]] | None:
    pairs: dict[int, int] = {}
    for _ in range(5):
        moved = scale * candidates @ rotation.T + shift
        distance = np.linalg.norm(points[:, None] - moved[None], axis=2)
        new: dict[int, int] = {}
        for flat in np.argsort(distance, axis=None):
            a, b = divmod(int(flat), len(candidates))
            if distance[a, b] > tolerance:
                break
            if a not in new and b not in new.values():
                new[a] = b
        if len(new) < 3:
            return None
        if new == pairs:
            break
        pairs = new
        rows, columns = np.asarray(list(pairs)), np.asarray(list(pairs.values()))
        scales, rotations, shifts = _similarities(candidates[columns][None], points[rows][None])
        scale, rotation, shift = float(scales[0]), rotations[0], shifts[0]
    residuals = {a: float(np.linalg.norm(scale * rotation @ candidates[b] + shift - points[a])) for a, b in pairs.items()}
    singular = np.linalg.svd(points[list(pairs)] - points[list(pairs)].mean(axis=0), compute_uv=False)
    if singular[1] < MIN_SPREAD_RATIO * singular[0]:
        return None
    return (scale, rotation, shift, pairs, residuals) if max(residuals.values()) <= tolerance else None


def _log_chance(
    pairs: dict[int, int], residuals: dict[int, float], points: np.ndarray, candidates: np.ndarray, scale: float, rotation: np.ndarray,
    up: np.ndarray, prior: Prior | None, tolerance: float,
) -> float:
    """log10 of the expected number of solutions at least this good among candidates scattered by chance.

    For every rank: how many ways there are to pick that many points and candidates, times the chance that they agree.
    """
    chosen = np.asarray(sorted(pairs, key=pairs.get))
    length = float(np.linalg.norm(np.ptp(points, axis=0)))
    # Candidates scatter over the site and mostly near the ground.
    placed = scale * candidates @ rotation.T
    extent = np.maximum(np.percentile(placed, 90, axis=0) - np.percentile(placed, 10, axis=0), [length * 0.5, length * 0.5, 2.0])
    tilt = math.degrees(math.acos(float(np.clip(rotation[2] @ up, -1.0, 1.0))))
    best = math.inf
    for count in range(3, len(chosen) + 1):
        subset = chosen[:count]
        error = max(0.02, max(residuals[a] for a in subset), 0.25 * tolerance)
        rank = max(pairs[a] for a in subset) + 1
        choices = _log_factorial(len(points)) - _log_factorial(len(points) - count) - _log_factorial(count)
        choices += _log_factorial(rank) - _log_factorial(rank - count)
        # two free side ratios of the first triangle, then every further point has to be hit in space
        agree = 2.0 * math.log10(min(1.0, 4.0 * error / length))
        hit = math.pi * error ** 2 / (extent[0] * extent[1]) * min(1.0, 2.0 * error / extent[2])
        agree += (count - 3) * math.log10(min(1.0, hit))
        best = min(best, choices + agree)
    if prior is not None:
        best += math.log10(prior.scale) + 2.0 * math.log10(prior.angle_deg / 90.0) + math.log10(prior.angle_deg / 180.0)
        best += 2.0 * math.log10(min(1.0, 2.0 * prior.shift_m / max(length, 1.0)))
    else:
        best += (tilt / 10.0) ** 2 / 4.6  # the photos look straight down on average, more or less
    return best + math.log10(max(1, len(pairs) - 2))


def _log_factorial(value: int) -> float:
    return math.lgamma(value + 1) / math.log(10.0)
