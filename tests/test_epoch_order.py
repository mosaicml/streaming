# Copyright 2024 MosaicML Streaming authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from streaming import Stream, StreamingDataset
from streaming.base.batching import generate_work
from streaming.base.world import World
from tests.common.utils import convert_to_mds


def make_dataset(root: Path, size_limit: int = 256, **kwargs: Any) -> StreamingDataset:
    streams = []
    for i, choose in enumerate([109, 38]):
        local = str(root / str(i))
        convert_to_mds(out_root=local,
                       dataset_name='sequencedataset',
                       num_samples=81,
                       size_limit=size_limit)
        streams.append(Stream(local=local, choose=choose))
    return StreamingDataset(streams=streams,
                            batch_size=4,
                            num_canonical_nodes=2,
                            shuffle_block_size=64,
                            **kwargs)


@pytest.mark.parametrize('shuffle', [False, True])
def test_resume_order(tmp_path: Path, shuffle: bool, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    dataset = make_dataset(Path('.'), shuffle=shuffle)
    original = World(1, 2, 1, 0)
    resumed = World(2, 1, 3, 0)
    full = generate_work('random', dataset, original, 3, 0)
    expected = generate_work('random', dataset, resumed, 3, 24)
    assert (expected == -1).any()
    dataset.epoch_order_cache = str(tmp_path / 'cache')
    np.testing.assert_array_equal(generate_work('random', dataset, original, 3, 0), full)
    dataset = make_dataset(Path('restart'),
                           shuffle=shuffle,
                           epoch_order_cache=dataset.epoch_order_cache)
    with patch.object(dataset, 'resample_streams', side_effect=AssertionError), \
            patch('streaming.base.batching.random.get_shuffle', side_effect=AssertionError):
        actual = generate_work('random', dataset, resumed, 3, 24)
    np.testing.assert_array_equal(actual, expected)


def test_order_cache_invalidation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    cache = tmp_path / 'cache'
    dataset = make_dataset(Path('.'), shuffle=True, epoch_order_cache=str(cache))
    world = World(1, 1, 1, 0)
    generate_work('random', dataset, world, 0, 0)

    def check_miss(epoch: int):
        with patch.object(dataset, 'resample_streams', wraps=dataset.resample_streams) as sample:
            order = generate_work('random', dataset, world, epoch, 0)
            sample.assert_called_once_with(epoch)
        with patch.object(dataset, 'epoch_order_cache', None):
            expected = generate_work('random', dataset, world, epoch, 0)
        np.testing.assert_array_equal(order, expected)

    check_miss(1)
    dataset = make_dataset(Path('resharded'),
                           size_limit=512,
                           shuffle=True,
                           epoch_order_cache=str(cache))
    check_miss(1)
    dataset.shuffle_seed += 1
    check_miss(1)
    dataset.shuffle_algo = 'naive'
    check_miss(1)
    dataset.streams[0].choose, dataset.streams[1].choose = 38, 109
    check_miss(1)
    path = cache / 'epoch_order.npz'
    with np.load(path, allow_pickle=False) as saved:
        data = dict(saved)
    data['order'][0] = dataset.num_samples
    np.savez(path, **data)
    check_miss(1)
    path.write_bytes(b'truncated')
    check_miss(1)
    assert len(list(cache.iterdir())) == 1


def test_cache_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    dataset = make_dataset(Path('.'), shuffle=True)
    world = World(1, 1, 1, 0)
    expected = generate_work('random', dataset, world, 0, 0)
    file = tmp_path / 'file'
    file.touch()
    dataset.epoch_order_cache = str(file)
    np.testing.assert_array_equal(generate_work('random', dataset, world, 0, 0), expected)
    assert file.read_bytes() == b''


def test_incompatible_batching(tmp_path: Path):
    with pytest.raises(ValueError, match='epoch_order_cache requires random batching'):
        StreamingDataset(local=str(tmp_path),
                         batching_method='stratified',
                         epoch_order_cache=str(tmp_path / 'cache'))
