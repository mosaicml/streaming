# Copyright 2022-2024 MosaicML Streaming authors
# SPDX-License-Identifier: Apache-2.0

"""Apportion shards/samples such that batches have samples randomly selected from streams."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Optional
from zipfile import BadZipFile

import numpy as np
from numpy.typing import NDArray

from streaming._version import __version__
from streaming.base.partition import get_partitions
from streaming.base.shuffle import get_shuffle
from streaming.base.world import World

if TYPE_CHECKING:
    from streaming.base.dataset import StreamingDataset

logger = logging.getLogger(__name__)


def _order_key(dataset: StreamingDataset, epoch: int) -> str:
    # The order maps positions to row numbers, independent of the contents of those rows.
    # Stream boundaries and shard sizes are checked separately as arrays.
    settings = [
        1, __version__, np.__version__, epoch, dataset.epoch_size, dataset.sampling_method,
        dataset.sampling_granularity, dataset.epoch_seed_change, dataset.shuffle,
        dataset.shuffle_algo, dataset.shuffle_seed, dataset.shuffle_block_size,
        dataset.num_canonical_nodes, [s.choose for s in dataset.streams]
    ]
    return json.dumps(settings, default=int)


def _load_order(path: Path, key: str, dataset: StreamingDataset) -> Optional[NDArray[np.int64]]:
    try:
        with np.load(path, allow_pickle=False) as cache:
            if (cache['key'].item() == key and
                    np.array_equal(cache['shards'], dataset.shards_per_stream) and
                    np.array_equal(cache['sizes'], dataset.samples_per_shard)):
                order = cache['order']
                if (order.dtype == np.int64 and order.shape == (dataset.epoch_size,) and
                        order.min(initial=0) >= 0 and order.max(initial=-1) < dataset.num_samples):
                    return order
    except FileNotFoundError:
        pass
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile) as err:
        logger.warning('Ignoring unreadable epoch order at %s: %s', path, err)
    return None


def _save_order(path: Path, key: str, dataset: StreamingDataset, order: NDArray[np.int64]) -> None:
    # Publish only complete files, even when multiple local leaders miss concurrently.
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            temp_path = Path(tmp) / path.name
            np.savez(temp_path,
                     key=key,
                     shards=dataset.shards_per_stream,
                     sizes=dataset.samples_per_shard,
                     order=order)
            os.replace(temp_path, path)
    except OSError as err:
        logger.warning('Could not cache epoch order at %s: %s', path, err)


def generate_work_random_batching(dataset: StreamingDataset, world: World, epoch: int,
                                  sample_in_epoch: int) -> NDArray[np.int64]:
    """Generate this epoch's arrangement of samples for ``random`` batching.

    This is only called in local rank zero. When ``batching_method`` is set to ``random``,
    which is the default case, each batch consists of samples selected at random from across
    all streams.

    Args:
        dataset (StreamingDataset): Dataset to generate the partition for.
        world (World): World state.
        epoch (int): Which epoch it is.
        sample_in_epoch (int): Where we are in the epoch.

    Returns:
        NDArray[np.int64]: The epoch (num physical nodes, ranks per node, workers per rank,
            batches per worker, batch size).
    """
    # Ensure that num_canonical_nodes has been set.
    if dataset.num_canonical_nodes is None:
        raise RuntimeError(f'`num_canonical_nodes` can never be None. ' +
                           f'Provide a positive integer.')

    # Cache the global mapping, never the partition for a particular topology or offset.
    cache_dir = getattr(dataset, 'epoch_order_cache', None)
    cache = None
    small_per_big = None
    if cache_dir is not None:
        cache = (Path(cache_dir) / 'epoch_order.npz', _order_key(dataset, epoch))
        small_per_big = _load_order(*cache, dataset)

    shuffle_units = None
    if small_per_big is None:
        shuffle_units, small_per_big = dataset.resample_streams(epoch)

    batch_size = dataset.batch_size
    assert isinstance(batch_size, int), f'Batch size must be an integer. Got {type(batch_size)}.'

    # Partition the global sample space (of resampled "big" sample IDs) into a tensor of shape
    # (num physical nodes, ranks per node, workers per rank, batches per worker, samples per
    # batch) such that we have an elastically deterministic sample order.
    big_ids = get_partitions(dataset.partition_algo, dataset.epoch_size,
                             dataset.num_canonical_nodes, world.num_nodes, world.ranks_per_node,
                             world.workers_per_rank, batch_size, sample_in_epoch,
                             dataset.initial_physical_nodes)

    if shuffle_units is not None and dataset.shuffle:
        if not isinstance(dataset.shuffle_block_size, int):
            raise TypeError(f'Dataset `shuffle_block_size` must be an integer. ' +
                            f'Got {type(dataset.shuffle_block_size)} instead.')
        shuffle = get_shuffle(dataset.shuffle_algo, shuffle_units, dataset.num_canonical_nodes,
                              dataset.shuffle_seed, epoch, dataset.shuffle_block_size)
        if cache is None:
            big_ids = np.where(big_ids != -1, shuffle[big_ids], -1)
        else:
            small_per_big = small_per_big[shuffle]

    if cache is not None and shuffle_units is not None:
        _save_order(*cache, dataset, small_per_big)

    # Now that we have partitioning and shuffled with hallucinated "big" sample IDs, we don't
    # need them anymore, and can convert back to underlying "small" sample IDs.
    return np.where(big_ids != -1, small_per_big[big_ids], -1)
