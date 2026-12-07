# Copyright 2022-2024 MosaicML Streaming authors
# SPDX-License-Identifier: Apache-2.0

import operator
import os
from pathlib import Path
from shutil import rmtree
from typing import Any

import pytest
from torch.utils.data import DataLoader

from streaming import MDSWriter, Stream, StreamingDataset
from tests.common.utils import convert_to_mds


@pytest.mark.parametrize('compression', [None, 'zstd'])
@pytest.mark.parametrize('source_kind', ['local_only', 'same_path', 'linked_split'])
def test_cache_pressure_preserves_local_source(tmp_path: Path, compression: str | None,
                                               source_kind: str):
    """A mixed-stream cache can rotate downloads without evicting source data."""
    source = tmp_path / 'source' / 'train'
    remote = tmp_path / 'remote' / 'train'
    cache = tmp_path / 'cache'
    for path, count in ((source, 2), (remote, 20)):
        with MDSWriter(out=str(path),
                       columns={'data': 'bytes'},
                       compression=compression,
                       size_limit=3072) as writer:
            for i in range(count):
                writer.write({'data': bytes([i]) * 2048})
    original = {path.name: path.read_bytes() for path in source.iterdir()}

    remote_source = None
    if source_kind == 'same_path':
        remote_source = str(source.parent) + os.sep
    elif source_kind == 'linked_split':
        alias = tmp_path / 'alias'
        alias.mkdir()
        (alias / 'train').symlink_to(source, target_is_directory=True)
        remote_source = str(alias)

    dataset = StreamingDataset(streams=[
        Stream(local=str(source.parent), remote=remote_source, keep_zip=False),
        Stream(remote=str(remote.parent), local=str(cache)),
    ],
                               split='train',
                               batch_size=1,
                               cache_limit='16kb')
    for i in range(20):
        assert dataset.get_item(i + 2)['data'] == bytes([i]) * 2048

    assert {path.name: path.read_bytes() for path in source.iterdir()} == original
    assert len(list((cache / 'train').glob('*.mds'))) < 20
    assert dataset.get_item(2)['data'] == bytes(2048)
    with pytest.raises(ValueError, match='without a separate remote copy'):
        dataset.evict_shard(0)
    assert dataset.get_item(0)['data'] == bytes(2048)
    assert all((source / name).read_bytes() == data for name, data in original.items())


def test_insufficient_cache_preserves_source_and_allows_retry(tmp_path: Path):
    """Fail before marking a download as in progress if eviction cannot make room."""
    source = tmp_path / 'source'
    remote = tmp_path / 'remote'
    for path, count in ((source, 10), (remote, 1)):
        with MDSWriter(out=str(path), columns={'data': 'bytes'}, size_limit=3072) as writer:
            for i in range(count):
                writer.write({'data': bytes([i]) * 2048})
    original = {path.name: path.read_bytes() for path in source.iterdir()}

    dataset = StreamingDataset(streams=[
        Stream(remote=str(source), local=str(source)),
        Stream(remote=str(remote), local=str(tmp_path / 'cache')),
    ],
                               batch_size=1,
                               cache_limit='16kb')
    with pytest.raises(ValueError, match='no downloadable local shards'):
        dataset.get_item(10)
    assert {path.name: path.read_bytes() for path in source.iterdir()} == original
    assert not dataset._cache_filelock.is_locked

    dataset.cache_limit = 32_000
    dataset.prepare_shard(10, blocking=False)
    assert dataset.shards[10][0]['data'] == bytes(2048)


def validate(remote: str, local: str, dataset: StreamingDataset, keep_zip: bool,
             is_shard_evicted: bool):
    """Validate the number of files in a local directory in comparison to remote directory."""
    if is_shard_evicted:
        ops = operator.lt
    else:
        ops = operator.eq
    if keep_zip:
        if dataset.shards[0].compression:
            # Local has raw + zip, remote has zip.
            assert ops(
                set(filter(lambda f: f == 'index.json' or f.endswith('.zstd'), os.listdir(local))),
                set(os.listdir(remote)))
        else:
            # Local has raw + zip, remote has raw.
            assert ops(set(filter(lambda f: not f.endswith('.zstd'), os.listdir(local))),  \
                set(os.listdir(remote)))
    else:
        if dataset.shards[0].compression:
            # Local has raw, remote has zip.
            assert ops(set(os.listdir(local)),
                       {f.replace('.zstd', '') for f in os.listdir(remote)})
        else:
            # Local has raw, remote has raw.
            assert ops(set(os.listdir(local)), set(os.listdir(remote)))


def shard_eviction_disabled(remote: str, local: str, keep_zip: bool):
    """
    With shard eviction disabled.
    """
    dataset = StreamingDataset(remote=remote, local=local, keep_zip=keep_zip, batch_size=1)
    for _ in range(2):
        for sample in dataset:  # pyright: ignore
            pass

    validate(remote, local, dataset, keep_zip, False)
    rmtree(local, ignore_errors=False)


def shard_eviction_too_high(remote: str, local: str, keep_zip: bool):
    """
    With no shard evictions because cache_limit is bigger than the dataset.
    """
    dataset = StreamingDataset(remote=remote,
                               local=local,
                               keep_zip=keep_zip,
                               cache_limit=1_000_000,
                               batch_size=1)
    dataloader = DataLoader(dataset=dataset, num_workers=8)
    for _ in range(2):
        for _ in dataloader:
            pass
    validate(remote, local, dataset, keep_zip, False)
    rmtree(local, ignore_errors=False)


def shard_eviction(remote: str, local: str, keep_zip: bool):
    """
    With shard eviction because cache_limit is smaller than the whole dataset.
    """
    cache_limit = '120kb' if keep_zip else '100kb'
    dataset = StreamingDataset(remote=remote,
                               local=local,
                               keep_zip=keep_zip,
                               cache_limit=cache_limit,
                               batch_size=1)
    dataloader = DataLoader(dataset=dataset, num_workers=8)
    for _ in range(2):
        for _ in dataloader:
            pass
    validate(remote, local, dataset, keep_zip, True)
    rmtree(local, ignore_errors=False)


def manual_shard_eviction(remote: str, local: str, keep_zip: bool):
    """
    Manually downloading and evicting shards.
    """
    dataset = StreamingDataset(remote=remote, local=local, keep_zip=keep_zip, batch_size=1)

    for shard_id in range(dataset.num_shards):
        dataset.prepare_shard(shard_id)

    full = set(os.listdir(local))

    for shard_id in range(dataset.num_shards):
        dataset.evict_shard(shard_id)

    assert os.listdir(local) == ['index.json']

    for sample_id in range(dataset.num_samples):
        dataset[sample_id]

    assert set(os.listdir(local)) == full
    rmtree(local, ignore_errors=False)


def cache_limit_too_low(remote: str, local: str, keep_zip: bool):
    """
    With impossible shard eviction settings because cache_limit is set too low.
    """
    with pytest.raises(ValueError):
        dataset = StreamingDataset(remote=remote, local=local, cache_limit='1kb', batch_size=1)
        for _ in dataset:
            pass
    rmtree(local, ignore_errors=False)


funcs = [
    shard_eviction_disabled, shard_eviction_too_high, shard_eviction, manual_shard_eviction,
    cache_limit_too_low
]


@pytest.mark.usefixtures('local_remote_dir')
@pytest.mark.parametrize('func', list(funcs))
def test_eviction_nozip(local_remote_dir: tuple[str, str], func: Any):
    num_samples = 5_000
    local, remote = local_remote_dir
    columns = {'data': 'bytes'}
    compression = None
    hashes = None
    size_limit = 500

    with MDSWriter(out=remote,
                   columns=columns,
                   compression=compression,
                   hashes=hashes,
                   size_limit=size_limit) as out:
        for _ in range(num_samples):
            sample = {'data': b'\0'}
            out.write(sample)

    func(remote, local, False)


@pytest.mark.usefixtures('local_remote_dir')
@pytest.mark.parametrize('func', list(funcs))
def test_eviction_zip_nokeep(local_remote_dir: tuple[str, str], func: Any):
    num_samples = 5_000
    local, remote = local_remote_dir
    columns = {'data': 'bytes'}
    compression = 'zstd'
    hashes = None
    size_limit = 500

    with MDSWriter(out=remote,
                   columns=columns,
                   compression=compression,
                   hashes=hashes,
                   size_limit=size_limit) as out:
        for _ in range(num_samples):
            sample = {'data': b'\0'}
            out.write(sample)

    func(remote, local, False)


@pytest.mark.usefixtures('local_remote_dir')
@pytest.mark.parametrize('func', list(funcs))
def test_eviction_zip_keep(local_remote_dir: tuple[str, str], func: Any):
    num_samples = 5_000
    local, remote = local_remote_dir
    columns = {'data': 'bytes'}
    compression = 'zstd'
    hashes = None
    size_limit = 500

    with MDSWriter(out=remote,
                   columns=columns,
                   compression=compression,
                   hashes=hashes,
                   size_limit=size_limit) as out:
        for _ in range(num_samples):
            sample = {'data': b'\0'}
            out.write(sample)

    func(remote, local, True)


@pytest.mark.parametrize('cache_limit', ['2048'])
@pytest.mark.usefixtures('local_remote_dir')
def test_cache_limit_lower_than_index_json(local_remote_dir: Any, cache_limit: str):
    remote_dir, local_dir = local_remote_dir
    convert_to_mds(out_root=remote_dir,
                   dataset_name='sequencedataset',
                   num_samples=1000,
                   compression=None,
                   size_limit=2048)

    with pytest.raises(ValueError, match='Minimum cache usage.*is larger than the cache limit*'):
        _ = StreamingDataset(local=local_dir,
                             remote=remote_dir,
                             shuffle=False,
                             batch_size=4,
                             cache_limit=cache_limit)


@pytest.mark.parametrize('cache_limit', ['5kb'])
@pytest.mark.parametrize('compression', [None, 'zstd:7'])
@pytest.mark.usefixtures('local_remote_dir')
def test_cache_limit_lower_than_few_shards(local_remote_dir: Any, cache_limit: str,
                                           compression: str):
    remote_dir, local_dir = local_remote_dir
    convert_to_mds(out_root=remote_dir,
                   dataset_name='sequencedataset',
                   num_samples=1000,
                   compression=compression,
                   size_limit=2048)

    with pytest.raises(ValueError,
                       match='Cache limit.*is too low. Increase the `cache_limit` to*'):
        _ = StreamingDataset(local=local_dir,
                             remote=remote_dir,
                             shuffle=False,
                             batch_size=4,
                             cache_limit=cache_limit)


@pytest.mark.usefixtures('local_remote_dir')
def test_cache_filelock_reuse(local_remote_dir: tuple[str, str]):
    """Test that _cache_filelock is reused across multiple calls instead of being recreated.

    This test verifies the fix for issue #963 where CACHE_FILELOCK constant had a mismatch
    with the actual attribute name, causing a new FileLock to be created on every call.
    """
    num_samples = 1000
    local, remote = local_remote_dir
    columns = {'data': 'bytes'}
    compression = None
    hashes = None
    size_limit = 500

    # Create a small dataset
    with MDSWriter(out=remote,
                   columns=columns,
                   compression=compression,
                   hashes=hashes,
                   size_limit=size_limit) as out:
        for _ in range(num_samples):
            sample = {'data': b'\0'}
            out.write(sample)

    dataset = StreamingDataset(remote=remote, local=local, batch_size=1)

    # First call to prepare_shard should create the filelock
    dataset.prepare_shard(0)
    assert hasattr(dataset, '_cache_filelock'), 'Expected _cache_filelock to be created'

    # Store reference to the filelock object
    first_filelock = dataset._cache_filelock

    # Second call to prepare_shard should reuse the same filelock
    if dataset.num_shards > 1:
        dataset.prepare_shard(1)
        second_filelock = dataset._cache_filelock
        assert first_filelock is second_filelock, \
            'Expected _cache_filelock to be reused, not recreated'

    # Call evict_coldest_shard and verify filelock is still the same
    if dataset.num_shards > 0:
        dataset.evict_coldest_shard()
        third_filelock = dataset._cache_filelock
        assert first_filelock is third_filelock, \
            'Expected _cache_filelock to be reused in evict_coldest_shard'

    # Call evict_shard and verify filelock is still the same
    if dataset.num_shards > 1:
        dataset.prepare_shard(1)  # Prepare shard 1 again
        dataset.evict_shard(1)
        fourth_filelock = dataset._cache_filelock
        assert first_filelock is fourth_filelock, \
            'Expected _cache_filelock to be reused in evict_shard'

    rmtree(local, ignore_errors=False)
