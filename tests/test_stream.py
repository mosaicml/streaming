# Copyright 2022-2024 MosaicML Streaming authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import os
import shutil
import tempfile
import threading
from typing import Any, Optional

import pytest
from _pytest.monkeypatch import MonkeyPatch

from streaming import Stream, StreamingDataset
from streaming.base.compression import compress
from streaming.base.distributed import barrier
from streaming.base.format import FileInfo
from streaming.base.registry_utils import construct_from_registry
from streaming.base.stream import streams_registry
from tests.common.utils import convert_to_mds


@pytest.mark.world_size(2)
def test_local_is_none_with_no_split() -> None:
    remote = 'remote_dir'
    remote_hash = hashlib.blake2s(remote.encode('utf-8'), digest_size=16).hexdigest()
    local = os.path.join(tempfile.gettempdir(), remote_hash) + '/'
    shutil.rmtree(local, ignore_errors=True)
    barrier()
    stream = Stream(remote=remote, local=None)
    assert local == stream.local
    shutil.rmtree(local, ignore_errors=True)


@pytest.mark.world_size(2)
def test_local_is_none_with_split() -> None:
    remote = 'remote_dir'
    remote_hash = hashlib.blake2s(remote.encode('utf-8'), digest_size=16).hexdigest()
    local = os.path.join(tempfile.gettempdir(), remote_hash, 'train')
    shutil.rmtree(local, ignore_errors=True)
    barrier()
    stream = Stream(remote=remote, local=None, split='train')
    assert local == stream.local
    shutil.rmtree(local, ignore_errors=True)


@pytest.mark.world_size(2)
@pytest.mark.parametrize('split', [None, 'train'])
def test_local_exists(split: Optional[str]) -> None:
    local = tempfile.mkdtemp()
    remote = 'remote_dir'
    stream = Stream(remote=remote, local=local, split=split)
    assert local == stream.local
    shutil.rmtree(local, ignore_errors=True)


def test_existing_local_raises_exception(monkeypatch: MonkeyPatch) -> None:
    local = tempfile.mkdtemp()
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: local)
    with pytest.raises(FileExistsError, match=f'Could not create a temporary local directory.*'):
        _ = Stream()
    shutil.rmtree(local, ignore_errors=True)


@pytest.mark.usefixtures('local_remote_dir')
def test_missing_index_json_local(local_remote_dir: Any):
    num_samples = 117
    remote_dir, _ = local_remote_dir
    convert_to_mds(out_root=remote_dir, dataset_name='sequencedataset', num_samples=num_samples)
    if os.path.exists(os.path.join(remote_dir, 'index.json')):
        os.remove(os.path.join(remote_dir, 'index.json'))
    else:
        raise Exception(f"Missing {os.path.join(remote_dir, 'index.json')}")
    stream = Stream(remote=None, local=remote_dir)
    with pytest.raises(RuntimeError, match='No `remote` provided, but local file.*'):
        _ = StreamingDataset(streams=[stream], batch_size=1)


@pytest.mark.parametrize('remote, local', [('remote_dir', tempfile.mkdtemp()),
                                           ('remote_dir', None), (None, tempfile.mkdtemp())])
def test_construct_stream_from_registry(remote: Any, local: Any):
    kwargs = {
        'remote': remote,
        'local': local,
    }

    if local is None:
        remote_hash = hashlib.blake2s(remote.encode('utf-8'), digest_size=16).hexdigest()
        local = os.path.join(tempfile.gettempdir(), remote_hash) + '/'
        shutil.rmtree(local, ignore_errors=True)
        barrier()

    stream_instance = construct_from_registry(
        'stream',
        streams_registry,
        partial_function=False,
        kwargs=kwargs,
    )

    assert isinstance(stream_instance, Stream)
    assert remote == stream_instance.remote
    assert local == stream_instance.local

    shutil.rmtree(local, ignore_errors=True)


@pytest.mark.parametrize('safe_keep_zip', [True, False])
def test_concurrent_decompress_shard_part(tmp_path: Any, monkeypatch: MonkeyPatch,
                                          safe_keep_zip: bool) -> None:
    raw_filename = os.path.join(tmp_path, 'shard.00000.mds')
    zip_filename = os.path.join(tmp_path, 'shard.00000.mds.zst')
    payload = b'hello streaming ' * 1024
    with open(zip_filename, 'wb') as f:
        f.write(compress('zstd', payload))

    stream = Stream(remote=None, local=str(tmp_path))
    stream.safe_keep_zip = safe_keep_zip
    file_info = FileInfo(basename=os.path.basename(zip_filename),
                         bytes=os.path.getsize(zip_filename),
                         hashes={})

    barrier = threading.Barrier(2)
    orig_rename = os.rename
    orig_replace = os.replace

    def synchronized_rename(src: str, dst: str) -> None:
        barrier.wait(timeout=5)
        orig_rename(src, dst)

    def synchronized_replace(src: str, dst: str) -> None:
        barrier.wait(timeout=5)
        orig_replace(src, dst)

    errors: list[Exception] = []

    def worker() -> None:
        try:
            stream._decompress_shard_part(file_info, zip_filename, raw_filename, 'zstd')
        except Exception as e:
            errors.append(e)

    monkeypatch.setattr(os, 'rename', synchronized_rename)
    monkeypatch.setattr(os, 'replace', synchronized_replace)
    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert not errors, errors
    assert os.path.isfile(raw_filename)
    with open(raw_filename, 'rb') as f:
        assert f.read() == payload
    assert os.path.isfile(zip_filename) == safe_keep_zip
    assert sorted(os.listdir(tmp_path)) == sorted(
        ['shard.00000.mds', 'shard.00000.mds.zst'] if safe_keep_zip else ['shard.00000.mds'])
