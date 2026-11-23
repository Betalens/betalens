"""Bounded Excel workbooks with full large tables in companion Parquet files."""
from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
import uuid
from zipfile import ZipFile, ZIP_STORED

import pandas as pd


DUMP_FORMAT_VERSION = "excel-parquet-v1"
EXCEL_CELL_LIMIT = 250_000
EXCEL_ROW_LIMIT = 1_048_576
EXCEL_COLUMN_LIMIT = 16_384


def write_dump(filepath, metadata, tables):
    """Publish a workbook only after every companion table has been written."""
    target = Path(filepath)
    directory_name = target.stem + ".tables-" + uuid.uuid4().hex
    destination = target.parent / directory_name
    published_tables = False
    try:
        with tempfile.TemporaryDirectory(prefix="." + target.stem + "-", dir=target.parent) as temporary:
            root = Path(temporary)
            book = root / target.name
            manifest = []
            with pd.ExcelWriter(book, engine="openpyxl") as writer:
                pd.DataFrame({**metadata, "dump_format": DUMP_FORMAT_VERSION}.items(),
                             columns=["key", "value"]).to_excel(writer, sheet_name="meta", index=False)
                for name, value in tables:
                    if isinstance(value, pd.Series):
                        value = value.to_frame(name=name)
                    if not isinstance(value, pd.DataFrame):
                        continue
                    rows, columns = value.shape
                    write_index = isinstance(value.index, pd.DatetimeIndex)
                    sheet = name[:31]
                    large = (rows + 1 > EXCEL_ROW_LIMIT or columns + int(write_index) > EXCEL_COLUMN_LIMIT
                             or (rows + 1) * (columns + int(write_index)) > EXCEL_CELL_LIMIT)
                    record = dict(table=name, storage="parquet" if large else "excel", sheet=sheet,
                                  path="", rows=rows, columns=columns,
                                  index_freq=getattr(value.index, "freqstr", None))
                    if large:
                        (root / directory_name).mkdir(exist_ok=True)
                        value.to_parquet(root / directory_name / (name + ".parquet"), engine="pyarrow", index=True)
                        record["path"] = directory_name + "/" + name + ".parquet"
                    else:
                        value.to_excel(writer, sheet_name=sheet, index=write_index)
                    manifest.append(record)
                pd.DataFrame(manifest, columns=["table", "storage", "sheet", "path", "rows", "columns", "index_freq"]).to_excel(
                    writer, sheet_name="table_manifest", index=False)
            if (root / directory_name).is_dir():
                (root / directory_name).replace(destination)
                published_tables = True
            book.replace(target)
    except BaseException:
        if published_tables:
            shutil.rmtree(destination)
        raise
    return str(filepath)


def read_dump_table(xls, sheet, *, index_col=0, manifest=None):
    """Resolve companion tables while retaining legacy workbook support."""
    if manifest is not None and not manifest.empty:
        selected = manifest.loc[manifest["table"].eq(sheet)]
        if len(selected) > 1:
            raise ValueError("重复的回测导出表: " + sheet)
        if len(selected) and selected.iloc[0].storage == "parquet":
            row = selected.iloc[0]
            path = _companion_path(xls.io, row.path, sheet)
            frame = pd.read_parquet(path, engine="pyarrow")
            if frame.shape != (int(row.rows), int(row.columns)):
                raise ValueError("回测附属表形状与清单不符: " + sheet)
            if isinstance(frame.index, pd.DatetimeIndex) and pd.notna(row.index_freq):
                frame.index.freq = row.index_freq
            return frame
    if sheet not in xls.sheet_names:
        return None
    return pd.read_excel(xls, sheet_name=sheet, index_col=index_col)


def _companion_path(filepath, relative, table):
    base = Path(filepath).resolve().parent
    relative = Path(str(relative))
    path = (base / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(base) or path.suffix != ".parquet":
        raise ValueError("无效的回测附属表路径: " + table)
    if not path.is_file():
        raise FileNotFoundError("回测附属表缺失，请同时保留 Excel 与其 .tables-* 目录: " + str(path))
    return path


def bundle_dump(filepath):
    """Package a workbook and exactly its referenced tables for download."""
    book = Path(filepath)
    with pd.ExcelFile(book) as xls:
        manifest = (pd.read_excel(xls, sheet_name='table_manifest')
                    if 'table_manifest' in xls.sheet_names else None)
    companions = [] if manifest is None else [(_companion_path(book, row.path, row.table), str(row.path))
        for row in manifest.itertuples(index=False) if row.storage == 'parquet']
    if not companions:
        return str(filepath)
    target = book.with_suffix('.zip')
    with tempfile.TemporaryDirectory(prefix='.' + book.stem + '-bundle-', dir=book.parent) as temporary:
        temporary_zip = Path(temporary) / target.name
        with ZipFile(temporary_zip, 'w', compression=ZIP_STORED, allowZip64=True) as archive:
            archive.write(book, book.name)
            for source, relative in companions:
                archive.write(source, relative)
        temporary_zip.replace(target)
    return str(target)
