# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Exact SIFT matching on the GPU with PyTorch, in place of COLMAP's SiftGPU matcher (non-commercial licence).

Usage: ``python -m samcloud.colmap.matching <colmap> exhaustive_matcher|sequential_matcher|spatial_matcher|matches_importer <options>``

The arguments are those of the COLMAP matcher this call replaces. COLMAP's own pair generators choose the image pairs,
so every mode compares the same pairs as before. Matches go into the COLMAP database, then COLMAP verifies their
geometry on the CPU (``geometric_verifier``). Pairs already in the database are skipped, so an interrupted run
continues. Without a usable CUDA device COLMAP's CPU matcher runs with the same arguments; SiftGPU never does.
"""

from __future__ import annotations

import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

# COLMAP's defaults for SIFT (SiftMatching.max_distance / max_ratio, TwoViewGeometry.min_num_inliers).
MAX_DISTANCE = 0.7
MAX_RATIO = 0.8
MIN_MATCHES = 15
_UNIT = 512.0 * 512.0  # squared length of a SIFT descriptor stored as uint8
_MAX_SIMILARITIES = 200_000_000  # per block (0.8 GB float32); larger image pairs are compared in blocks


def _two_best(first, second, buffer):
    """Best index, best and second-best similarity in ``second`` for each row of ``first``."""
    import torch

    rows = max(1, len(buffer) // len(second))
    index, best, runner_up = [], [], []
    for start in range(0, len(first), rows):
        block = first[start:start + rows]
        similarity = buffer[:len(block) * len(second)].view(len(block), len(second))
        torch.mm(block, second.T, out=similarity)
        value, position = similarity.max(1)
        similarity.scatter_(1, position[:, None], 0.0)
        index.append(position)
        best.append(value)
        runner_up.append(similarity.max(1).values)
    return torch.cat(index), torch.cat(best), torch.cat(runner_up)


def match_descriptors(
    first, second, *, max_distance: float = MAX_DISTANCE, max_ratio: float = MAX_RATIO, buffer=None,
):
    """Mutual nearest neighbours of two uint8 descriptor tensors as an (m, 2) index tensor.

    Same rule as COLMAP: the angle to the best neighbour is at most ``max_distance`` and below ``max_ratio`` times
    the angle to the second best, in both directions. uint8 products summed over 128 values stay below 2^24, so
    float32 is exact. ``buffer`` (1-D float32, at least as long as either set) is reused for the similarities: a new
    block for every pair size would let PyTorch reserve the whole GPU memory.
    """
    import torch

    first, second = first.float(), second.float()
    if buffer is None:
        buffer = torch.empty(max(len(first) * len(second), 1), device=first.device)

    def accepted(best, runner_up):
        angle = torch.acos((best / _UNIT).clamp(max=1.0))
        return (angle <= max_distance) & (angle < max_ratio * torch.acos((runner_up / _UNIT).clamp(max=1.0)))

    if not len(first) or not len(second):
        return torch.empty((0, 2), dtype=torch.long, device=first.device)
    index, best, runner_up = _two_best(first, second, buffer)
    rows = torch.nonzero(accepted(best, runner_up))[:, 0]
    if not len(rows):
        return torch.empty((0, 2), dtype=torch.long, device=first.device)
    columns = index[rows]
    back, best, runner_up = _two_best(second[columns], first, buffer)
    keep = (back == rows) & accepted(best, runner_up)
    return torch.stack((rows[keep], columns[keep]), 1)


class _Descriptors:
    """Least recently used descriptors on the GPU; the rest stays in the database."""

    def __init__(self, database, device: str) -> None:
        import torch

        self.database, self.device = database, device
        free = torch.cuda.mem_get_info()[0] if device == "cuda" else 2 * 2**30
        self.budget = max(free // 3, 256 * 2**20)
        self.used = 0
        self.items: OrderedDict[int, object] = OrderedDict()

    def __getitem__(self, image_id: int):
        import torch

        if image_id in self.items:
            self.items.move_to_end(image_id)
            return self.items[image_id]
        data = np.array(self.database.read_descriptors(image_id).data, dtype=np.uint8).reshape(-1, 128)
        value = torch.from_numpy(data).to(self.device)
        self.items[image_id] = value
        self.used += value.numel()
        while self.used > self.budget and len(self.items) > 2:
            self.used -= self.items.popitem(last=False)[1].numel()
        return value


def _options(arguments: list[str]) -> dict[str, str]:
    if len(arguments) % 2 or any(not name.startswith("--") for name in arguments[::2]):
        raise ValueError(f"Expected '--name value' pairs: {arguments}")
    return dict(zip([name[2:] for name in arguments[::2]], arguments[1::2], strict=True))


def _pair_generator(command: str, options: dict[str, str], database):
    """COLMAP's own pair generator for the matcher ``command``."""
    import pycolmap

    kinds = {
        "exhaustive_matcher": (pycolmap.ExhaustivePairGenerator, pycolmap.ExhaustivePairingOptions, "ExhaustiveMatching."),
        "sequential_matcher": (pycolmap.SequentialPairGenerator, pycolmap.SequentialPairingOptions, "SequentialMatching."),
        "spatial_matcher": (pycolmap.SpatialPairGenerator, pycolmap.SpatialPairingOptions, "SpatialMatching."),
        "matches_importer": (pycolmap.ImportedPairGenerator, pycolmap.ImportedPairingOptions, ""),
    }
    generator, pairing_type, prefix = kinds[command]
    pairing = pairing_type()
    if command == "matches_importer":
        if options.pop("match_type", "pairs") != "pairs":
            raise ValueError("Only match_type pairs is supported")
        pairing.match_list_path = options.pop("match_list_path")
    for name in [name for name in options if prefix and name.startswith(prefix)]:
        key, text = name.removeprefix(prefix), options.pop(name)
        current = getattr(pairing, key)
        setattr(pairing, key, text not in ("0", "false") if isinstance(current, bool) else type(current)(text))
    return generator(pairing, database)


def match_database(command: str, options: dict[str, str], *, device: str = "cuda") -> int:
    """Match every selected pair that is not in the database yet; returns the number of compared pairs."""
    import pycolmap
    import torch

    options = dict(options)
    path = options.pop("database_path")
    options.pop("FeatureMatching.use_gpu", None)
    options.pop("FeatureMatching.rig_verification", None)  # read by run()
    skip_same_frame = options.pop("FeatureMatching.skip_image_pairs_in_same_frame", "0") == "1"
    compared = 0
    with pycolmap.Database.open(path) as database:
        generator = _pair_generator(command, options, database)
        if options:
            raise ValueError(f"Unsupported matcher options: {sorted(options)}")
        images = database.read_all_images()
        frame = {image.image_id: image.frame_id for image in images}
        count = {image_id: database.num_descriptors_for_image(image_id) for image_id in frame}
        buffer = torch.empty(_MAX_SIMILARITIES, device=device)
        descriptors = _Descriptors(database, device)
        while not generator.has_finished():
            pairs = generator.next()  # logs "Processing block/image [i/n]", which drives the progress display
            with pycolmap.DatabaseTransaction(database):
                for first, second in pairs:
                    if first == second or (skip_same_frame and frame[first] == frame[second]):
                        continue
                    if database.exists_matches(first, second):
                        continue
                    matches = np.empty((0, 2), dtype=np.uint32)
                    if min(count[first], count[second]) >= MIN_MATCHES:
                        found = match_descriptors(descriptors[first], descriptors[second], buffer=buffer)
                        if len(found) >= MIN_MATCHES:
                            matches = found.cpu().numpy().astype(np.uint32)
                    database.write_matches(first, second, matches)  # an empty entry marks the pair as done
                    compared += 1
    return compared


def cuda_usable() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except (ImportError, OSError):
        return False


def run(colmap: str, command: str, arguments: list[str]) -> int:
    options = _options(arguments)
    if options.get("FeatureMatching.use_gpu", "0") != "0":
        raise ValueError("FeatureMatching.use_gpu 1 starts SiftGPU. Call COLMAP directly for that choice.")
    if not cuda_usable():
        print("No CUDA device for the own matcher. COLMAP matches on the CPU, which takes much longer.", flush=True)
        return subprocess.run([colmap, command, *arguments]).returncode
    compared = match_database(command, options)
    print(f"Matched {compared} image pairs on the GPU (PyTorch). Verifying their geometry.", flush=True)
    verifier = [
        colmap, "geometric_verifier", "--database_path", options["database_path"],
        "--rig_verification", options.get("FeatureMatching.rig_verification", "0"),
    ]
    code = subprocess.run(verifier).returncode
    if code:
        print(f"COLMAP geometric_verifier exited with code {code}. Retrying once with the existing database.", flush=True)
        code = subprocess.run(verifier).returncode
    return code


if __name__ == "__main__":
    sys.exit(run(sys.argv[1], sys.argv[2], sys.argv[3:]))
