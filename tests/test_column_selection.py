# Copyright 2022-2024 MosaicML Streaming authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from unittest.mock import patch

import pytest

from streaming import (CSVWriter, JSONWriter, LocalDataset, MDSWriter, Stream, StreamingDataset,
                       TSVWriter)
from streaming.base.format.mds import reader as mds_reader
from streaming.base.format.xsv import reader as xsv_reader


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return 'dataset'


@pytest.fixture
def write_samples(data_dir):

    def write(writer):
        columns = {'a': 'str', 'b': 'int', 'c': 'int', 'd': 'str'}
        samples = [
            {
                'a': 'skip this field',
                'b': 11,
                'c': 7,
                'd': 'first'
            },
            {
                'a': '',
                'b': 22,
                'c': 0,
                'd': 'second'
            },
        ]
        with writer(out=data_dir, columns=columns) as out:
            for sample in samples:
                out.write(sample)
        return samples

    return write


@pytest.mark.parametrize('writer', [MDSWriter, CSVWriter, TSVWriter, JSONWriter])
@pytest.mark.parametrize('dataset_type', [LocalDataset, StreamingDataset])
def test_column_selection(data_dir, write_samples, writer, dataset_type):
    samples = write_samples(writer)
    kwargs = {'batch_size': 1} if dataset_type is StreamingDataset else {}
    dataset = dataset_type(local=data_dir, columns=['b', 'd'], **kwargs)
    expected = [{'b': sample['b'], 'd': sample['d']} for sample in samples]
    assert [dataset[i] for i in range(len(samples))] == expected
    if dataset_type is StreamingDataset:
        assert list(dataset) == expected


@pytest.mark.parametrize('writer,reader,decoder', [
    (MDSWriter, mds_reader, 'mds_decode'),
    (CSVWriter, xsv_reader, 'xsv_decode'),
    (TSVWriter, xsv_reader, 'xsv_decode'),
])
def test_skip_unselected_decoders(data_dir, write_samples, writer, reader, decoder):
    samples = write_samples(writer)
    assert LocalDataset(data_dir)[0] == samples[0]
    dataset = LocalDataset(data_dir, columns=['b', 'd'])
    with patch.object(reader, decoder, wraps=getattr(reader, decoder)) as decode:
        assert dataset[0] == {'b': 11, 'd': 'first'}
        assert [call.args[0] for call in decode.call_args_list] == ['int', 'str']
    assert LocalDataset(data_dir, columns=[])[0] == {}


@pytest.mark.parametrize('dataset_type', [LocalDataset, StreamingDataset])
def test_unknown_column(data_dir, write_samples, dataset_type):
    write_samples(MDSWriter)
    with pytest.raises(ValueError, match='missing_field'):
        dataset_type(local=data_dir, columns=['missing_field'])


def test_missing_column_in_second_stream(data_dir, write_samples):
    write_samples(MDSWriter)
    with MDSWriter(out='other', columns={'b': 'int'}) as out:
        out.write({'b': 3})
    with pytest.raises(ValueError, match="Columns \\['d'\\]"):
        StreamingDataset(streams=[Stream(local=data_dir), Stream(local='other')], columns=['d'])


def test_unselected_unsafe_column(data_dir):
    with MDSWriter(out=data_dir, columns={'a': 'int', 'b': 'pkl'}) as out:
        out.write({'a': 1, 'b': 'value'})
    with pytest.raises(ValueError, match='unsafe type'):
        StreamingDataset(local=data_dir, columns=['a'])
