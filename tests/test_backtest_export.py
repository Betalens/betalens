"""Large daily accounts export in full and remain readable without DB queries."""
from pathlib import Path
import os
import shutil
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from betalens.analyst import Analyst
from betalens.backtest import exports
from betalens.analyst.presentation import build_downloads


def test_million_row_table_is_preserved_in_parquet_with_excel_manifest(tmp_path):
    frame = pd.DataFrame({'group': np.arange(1_504_930, dtype=np.int32)})
    frame.attrs['policy'] = 'dated_cash'
    path = tmp_path / 'large.xlsx'
    exports.write_dump(path, {}, [('research_group_executions', frame)])
    with pd.ExcelFile(path) as book:
        assert 'research_group_executions' not in book.sheet_names
        manifest = pd.read_excel(book, sheet_name='table_manifest')
        assert manifest.iloc[0].rows == len(frame)
        restored = exports.read_dump_table(book, 'research_group_executions', index_col=None, manifest=manifest)
    pd.testing.assert_frame_equal(restored, frame)
    assert restored.attrs == frame.attrs


def test_analyst_reads_companion_weights_and_returns_after_directory_move(tmp_path, monkeypatch):
    monkeypatch.setattr(exports, 'EXCEL_CELL_LIMIT', 2)
    days = pd.bdate_range('2024-01-02', periods=4)
    nav = pd.Series([1., 1.1, 1.05, 1.2], index=days, name='nav')
    weight = pd.DataFrame({'A': [.5, .45, .4, .3], 'cash': [.5, .55, .6, .7]}, index=days)
    forward = pd.DataFrame({'signal_date': [days[0]], 'code': ['A'], 'start_ts': [days[1]],
                            'end_ts': [days[2]], 'return': [.1], 'valid': [True], 'reason': ['']})
    original = tmp_path / 'original'
    original.mkdir()
    exports.write_dump(original/'run.xlsx', {'calculation_version': 'backtest-v3-daily-suspension-delist'},
                       [('nav', nav), ('daily_weight', weight), ('weight', weight*0), ('research_forward_returns', forward)])
    moved = tmp_path/'moved'
    shutil.copytree(original, moved)
    shutil.rmtree(original)
    loaded = Analyst.from_excel(moved/'run.xlsx')
    pd.testing.assert_series_equal(loaded.an.nav, nav)
    pd.testing.assert_frame_equal(loaded.an.weight, weight)
    pd.testing.assert_frame_equal(loaded.an.forward_returns, forward)
    manifest = pd.read_excel(moved/'run.xlsx', sheet_name='table_manifest')
    (moved / manifest.loc[manifest.table.eq('nav'), 'path'].iloc[0]).unlink()
    with pytest.raises(FileNotFoundError, match='附属表缺失'):
        Analyst.from_excel(moved/'run.xlsx')


def test_failed_export_does_not_replace_previous_workbook_or_publish_partial_tables(tmp_path, monkeypatch):
    path = tmp_path/'run.xlsx'
    small = pd.DataFrame({'A': [1.]})
    exports.write_dump(path, {}, [('nav', small)])
    original = path.read_bytes()
    monkeypatch.setattr(exports, 'EXCEL_CELL_LIMIT', 1)
    def fail(*args, **kwargs):
        raise RuntimeError('disk unavailable')
    monkeypatch.setattr(pd.DataFrame, 'to_parquet', fail)
    with pytest.raises(RuntimeError, match='disk unavailable'):
        exports.write_dump(path, {}, [('nav', small)])
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_manifest_cannot_read_a_parquet_file_outside_workbook_directory(tmp_path):
    path = tmp_path/'run.xlsx'
    exports.write_dump(path, {}, [])
    manifest = pd.DataFrame([dict(table='nav', storage='parquet', path='../secret.parquet')])
    with pd.ExcelFile(path) as book, pytest.raises(ValueError, match='无效的回测附属表路径'):
        exports.read_dump_table(book, 'nav', manifest=manifest)


def test_download_bundle_is_complete_after_extraction(tmp_path, monkeypatch):
    monkeypatch.setattr(exports, 'EXCEL_CELL_LIMIT', 2)
    nav = pd.Series([1., 1.1, 1.2], index=pd.bdate_range('2024-01-02', periods=3), name='nav')
    path = tmp_path/'SAMPLE_dump.xlsx'
    exports.write_dump(path, {}, [('nav', nav)])
    assert not build_downloads(tmp_path,'SAMPLE')['dump']['exists']
    bundle = exports.bundle_dump(path)
    assert build_downloads(tmp_path,'SAMPLE')['dump'] == {'path':bundle,'exists':True}
    extracted = tmp_path/'extract'
    with ZipFile(bundle) as archive:
        archive.extractall(extracted)
    loaded = Analyst.from_excel(extracted/path.name)
    pd.testing.assert_series_equal(loaded.an.nav, nav)


def test_downloads_ignore_previous_bundle_and_unreferenced_companions(tmp_path, monkeypatch):
    monkeypatch.setattr(exports, 'EXCEL_CELL_LIMIT', 2)
    nav = pd.Series([1., 1.1, 1.2], index=pd.bdate_range('2024-01-02', periods=3), name='nav')
    path = tmp_path/'SAMPLE_dump.xlsx'
    exports.write_dump(path, {}, [('nav', nav)])
    bundle = Path(exports.bundle_dump(path))
    previous_time = bundle.stat().st_mtime_ns
    monkeypatch.setattr(exports, 'EXCEL_CELL_LIMIT', 250_000)
    exports.write_dump(path, {}, [('nav', nav * 2)])
    os.utime(path, ns=(previous_time + 1, previous_time + 1))
    assert build_downloads(tmp_path, 'SAMPLE')['dump'] == {'path': str(path), 'exists': True}
    monkeypatch.setattr(exports, 'EXCEL_CELL_LIMIT', 2)
    exports.write_dump(path, {}, [('nav', nav * 3)])
    os.utime(path, ns=(previous_time + 1, previous_time + 1))
    assert not build_downloads(tmp_path, 'SAMPLE')['dump']['exists']
    exports.bundle_dump(path)
    assert build_downloads(tmp_path, 'SAMPLE')['dump'] == {'path': str(bundle), 'exists': True}
