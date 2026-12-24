"""Control of the global RNGs that PyMC-BART draws from.

PyMC-BART ignores the generator that ``pm.sample`` derives from ``random_seed``
and draws from two process-level sources instead: the NumPy legacy global RNG
and, inside ``numba.njit`` functions, the RNG of numba itself.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
from numba import njit


@njit  # type: ignore[untyped-decorator]
def _seed_numba(seed: int) -> None:
    """Seed the numba RNG, which is separate from the NumPy one."""
    np.random.seed(seed)


def _derive_seeds(seed: int | None) -> tuple[int, int]:
    """Return two 32-bit seeds from *seed*, or from OS entropy if ``None``."""
    first, second = np.random.SeedSequence(seed).generate_state(2)
    return int(first), int(second)


@contextmanager
def seeded_global_rngs(seed: int | None) -> Iterator[None]:
    """Seed the NumPy and numba global RNGs for the duration of the block.

    The NumPy state of the caller is restored on exit, also after an exception.
    numba has no public API to save its state, so its RNG is reseeded from OS
    entropy on exit to keep *seed* from leaking into later code.

    Both RNGs are shared by the code running in the block, so results are not
    reproducible if other threads draw from the NumPy global RNG meanwhile.

    Parameters
    ----------
    seed : int or None
        Seed for both RNGs. ``None`` uses fresh OS entropy.
    """
    numpy_seed, numba_seed = _derive_seeds(seed)
    numpy_state = np.random.get_state()
    try:
        np.random.seed(numpy_seed)
        _seed_numba(numba_seed)
        yield
    finally:
        np.random.set_state(numpy_state)
        _seed_numba(_derive_seeds(None)[1])
