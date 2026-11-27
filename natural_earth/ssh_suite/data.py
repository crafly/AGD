from __future__ import annotations

import hashlib
import io
import struct
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .core import FACTORS

INHABITED = ('Africa', 'Asia', 'Europe', 'North America', 'South America', 'Oceania')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def locate(root, stem):
    root = Path(root).resolve()
    for ext in ('.zip', '.dbf'):
        paths = sorted(p for p in root.rglob(stem+ext) if '.git' not in p.parts)
        if paths:
            hashes = {digest(p) for p in paths}
            if len(hashes) != 1:
                raise ValueError(f'Multiple different sources found for {stem}: {paths}')
            return paths[0]
    raise FileNotFoundError(f'Cannot find {stem}.zip or {stem}.dbf under {root}')


def read_dbf(stream):
    """Read NE DBF attributes directly; no shapefile geometry is needed for joining."""
    header = stream.read(32)
    n, header_len, record_len = struct.unpack_from('<IHH', header, 4)
    fields = []
    while stream.tell() < header_len:
        first = stream.read(1)
        if first == b'\r':
            break
        descriptor = first + stream.read(31)
        name = descriptor[:11].split(b'\0', 1)[0].decode('ascii')
        fields.append((name, chr(descriptor[11]), descriptor[16]))
    stream.seek(header_len)
    rows, deleted = [], 0
    for _ in range(n):
        record = stream.read(record_len)
        if len(record) != record_len:
            raise ValueError('Truncated DBF')
        if record[:1] == b'*':
            deleted += 1
            continue
        offset, row = 1, {}
        for name, kind, width in fields:
            value = record[offset:offset+width].decode('utf-8').strip(' \x00')
            offset += width
            if kind in ('N', 'F'):
                row[name] = float(value) if value and value.strip('*') else np.nan
            else:
                row[name] = value
        rows.append(row)
    return pd.DataFrame(rows), dict(dbf_header_records=n, deleted_dbf_records=deleted)


def attributes(path, stem):
    if path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as archive:
            members = [n for n in archive.namelist() if Path(n).name == stem+'.dbf']
            if len(members) != 1:
                raise ValueError(f'Expected exactly one DBF in {path}')
            return read_dbf(io.BytesIO(archive.read(members[0])))
    with path.open('rb') as stream:
        return read_dbf(stream)


def prepare(root):
    cpath = locate(root, 'ne_10m_populated_places')
    npath = locate(root, 'ne_10m_admin_0_countries')
    cities, cm = attributes(cpath, 'ne_10m_populated_places')
    countries, nm = attributes(npath, 'ne_10m_admin_0_countries')
    if countries.ADM0_A3.duplicated().any():
        raise ValueError('Country ADM0_A3 is not unique')
    lookup = countries.set_index('ADM0_A3')
    flow = [dict(step='raw_city_records', n=len(cities), change=0, n_countries=cities.ADM0_A3.nunique())]
    frame = cities.loc[pd.to_numeric(cities.POP_MAX, errors='coerce') > 0].copy()
    flow.append(dict(step='POP_MAX_gt_0', n=len(frame), change=len(frame)-flow[-1]['n'],n_countries=frame.ADM0_A3.nunique()))
    for field in FACTORS + ('REGION_UN', 'SUBREGION'):
        # Country fields are authoritative; never substitute city attributes.
        frame[field] = frame.ADM0_A3.map(lookup[field])
    frame = frame.loc[frame.CONTINENT.notna() & frame.CONTINENT.ne('')].copy()
    flow.append(dict(step='matched_CONTINENT', n=len(frame), change=len(frame)-flow[-1]['n'],n_countries=frame.ADM0_A3.nunique()))
    frame = frame.loc[frame.CONTINENT.isin(INHABITED)].copy().reset_index(drop=True)
    flow.append(dict(step='six_inhabited_continents', n=len(frame), change=len(frame)-flow[-1]['n'],n_countries=frame.ADM0_A3.nunique()))
    if set(frame.CONTINENT.unique()) != set(INHABITED):
        raise ValueError('All six continents are required')
    for field in FACTORS:
        if frame[field].isna().any() or frame[field].eq('').any():
            raise ValueError(f'Missing {field}; do not silently change the analysis sample')
    if not np.isfinite(frame[['POP_MAX', 'LONGITUDE', 'LATITUDE']].to_numpy(float)).all():
        raise ValueError('Invalid population or coordinates')
    frame.insert(0, 'CITY_ID', np.arange(1, len(frame)+1))
    keep = ['CITY_ID', 'NE_ID', 'NAME', 'NAMEASCII', 'ADM0NAME', 'ADM0_A3',
            'LATITUDE', 'LONGITUDE', 'POP_MAX', 'FEATURECLA'] + list(FACTORS) + ['REGION_UN', 'SUBREGION']
    metadata = dict(city_source=str(cpath), country_source=str(npath),
                    city_sha256=digest(cpath), country_sha256=digest(npath),
                    raw_city_records=len(cities), raw_country_records=len(countries),
                    final_city_records=len(frame), final_country_records=frame.ADM0_A3.nunique(),
                    city_dbf=cm, country_dbf=nm)
    return frame[keep], pd.DataFrame(flow), metadata
