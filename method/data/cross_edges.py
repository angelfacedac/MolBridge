"""为同一药对生成可复用的双向跨药边。"""

from fractions import Fraction
from hashlib import sha256
from math import ceil

import numpy as np

from .molecule import MoleculeEdges


def cross_edge_indices(
    left: MoleculeEdges, right: MoleculeEdges, density: float, seed: int,
) -> np.ndarray:
    """返回 [2, E] 的左右原子坐标，每对坐标代表两个方向。"""
    left_size, right_size = len(left.features), len(right.features)
    candidates = left_size * right_size
    count = ceil(Fraction(str(density)) * candidates)
    if count in (0, candidates):
        indices = np.arange(count)
        return np.stack(np.divmod(indices, right_size))

    # 同一个分子在缓存中有固定的原子顺序。用输入图生成种子，避开全局训练随机数。
    left_key, right_key = _molecule_key(left), _molecule_key(right)
    reverse = left_key > right_key
    first, second = sorted((left_key, right_key))
    pair_seed = sha256(first + second + str(seed).encode("ascii")).digest()
    rng = np.random.default_rng(int.from_bytes(pair_seed, byteorder="big"))
    indices = rng.permutation(candidates)[:count]
    if reverse:
        right_indices, left_indices = np.divmod(indices, left_size)
    else:
        left_indices, right_indices = np.divmod(indices, right_size)
    return np.stack((left_indices, right_indices))


def _molecule_key(graph: MoleculeEdges) -> bytes:
    digest = sha256()
    for tensor in graph:
        array = tensor.detach().cpu().numpy()
        digest.update(repr((array.shape, array.dtype.str)).encode("ascii"))
        digest.update(array.tobytes())
    return digest.digest()
