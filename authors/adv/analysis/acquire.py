"""Read the official NWB assets by byte range. Keep only analysis inputs locally."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import local
import io
import json
import os
import re
import sys
import time
import zlib
import hashlib
import h5py
import requests
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'source' / 'derived_inputs'
API = 'https://api.sandbox.dandiarchive.org/api'
THREAD = local()
BLOCK = 128 * 1024

def request_range(url, start, end):
    if not hasattr(THREAD, 'session'):
        THREAD.session = requests.Session()
    for attempt in range(5):
        try:
            r = THREAD.session.get(url, headers={'Range': f'bytes={start}-{end-1}'}, timeout=(12, 60))
            r.raise_for_status()
            assert r.status_code == 206 and len(r.content) == end-start
            assert r.headers['content-range'].startswith(f'bytes {start}-{end-1}/')
            return r.content
        except (requests.RequestException, AssertionError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)

class RangeFile(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0
        self.block = lru_cache(256)(self._block)
    def _block(self, i):
        return request_range(self.url, i*BLOCK, min(self.size, (i+1)*BLOCK))
    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.size][whence] + offset
        return self.pos
    def tell(self):
        return self.pos
    def readinto(self, target):
        start = self.pos
        n = min(len(target), self.size-start)
        if n > 4*BLOCK:
            target[:n] = request_range(self.url, start, start+n)
        else:
            for i in range(start//BLOCK, (start+n-1)//BLOCK+1):
                lo, hi = max(start, i*BLOCK), min(start+n, (i+1)*BLOCK)
                target[lo-start:hi-start] = self.block(i)[lo-i*BLOCK:hi-i*BLOCK]
        self.pos += n
        return n

def save(path, **kw):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **kw)
    os.replace(tmp, path)

def extract(asset):
    mouse = int(re.search(r'mouse-(\d+)', asset['path'])[1])
    dest = CACHE / f'm{mouse:02d}.npz'
    fields = CACHE / f'm{mouse:02d}_lfp.npz'
    if dest.exists() and fields.exists():
        return
    base = API + '/assets/' + asset['asset_id'] + '/download/'
    response = requests.get(base, allow_redirects=False, timeout=30)
    url = response.headers['Location']
    rf = RangeFile(url, asset['size'])
    with h5py.File(rf, 'r') as h:
        units = {k: v[:] for k,v in h['units'].items() if k in ['brain_area','id','cluster_id','waveform_mean','spike_times','spike_times_index']}
        trials = {k:v[:] for k,v in h['intervals/trials'].items()}
        trials.pop('id')
        series = h['processing/ecephys/LFP']
        arrays, pieces, checks, channels = {}, [], {}, []
        for a in range(1,4):
            group = series[f'lfp_area_{a}']
            ds=group['data']
            assert group['starting_time'][()] == 0 and group['starting_time'].attrs['rate'] == 500
            assert ds.attrs['unit']=='volts' and ds.attrs['conversion']==1 and ds.attrs['offset']==0
            assert ds.chunks[1] == 1 and ds.compression in ('gzip',None) and not ds.shuffle and not ds.fletcher32
            cols = np.rint((ds.shape[1]-1)*np.array([.25,.50,.75])).astype(int)
            channels.append([ds.shape[1],*cols])
            n, stride = ds.shape[0], ds.chunks[0]
            for j,col in enumerate(cols):
                key = f'a{a}c{j}'
                arrays[key]=np.empty(n,dtype=np.float32)
                for k in range(0,n,stride):
                    chunk=ds.id.get_chunk_info_by_coord((k,int(col)))
                    pieces.append((chunk.byte_offset,chunk.size,key,k,min(n-k,stride),ds.dtype.str,ds.compression if chunk.filter_mask==0 else None))
                checks[key]=np.array([ds[0,col],ds[n//2,col],ds[-1,col]],dtype=np.float32)
        # Sort and coalesce nearby extents. Verify the decoded channel against h5py.
        pieces.sort()
        groups=[]
        for piece in pieces:
            if groups and piece[0] - sum(groups[-1][-1][:2]) < 100_000 and piece[0]-groups[-1][0][0] < 4_000_000:
                groups[-1].append(piece)
            else:
                groups.append([piece])
        print('planned', mouse, len(groups),round(sum(sum(g[-1][:2])-g[0][0] for g in groups)/1e6), 'MB',flush=True)
        def read_group(parts):
            start=parts[0][0]
            blob=request_range(url,start,sum(parts[-1][:2]))
            for offset,size,key,k,length,dtype,comp in parts:
                raw=blob[offset-start:offset-start+size]
                if comp=='gzip':
                    raw=zlib.decompress(raw)
                arrays[key][k:k+length]=np.frombuffer(raw,dtype=dtype,count=length)
        with ThreadPoolExecutor(12) as pool:
            list(pool.map(read_group,groups))
        for key,x in arrays.items():
            assert np.isfinite(x).all() and np.array_equal(x[[0,len(x)//2,-1]],checks[key])
        assert len({len(x) for x in arrays.values()})==1
        save(dest, **units, **trials, channels=channels, n_samples=len(x))
        save(fields, **arrays)
        print('ready',mouse,len(units['id']),len(trials['start_time']),flush=True)
    rf.block.cache_clear()

if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    manifest=ROOT/'source/assets.json'
    if not manifest.exists():
        assets=requests.get(API+'/dandisets/218201/versions/draft/assets/',params={'page_size':50},timeout=30).json()['results']
        assert len(assets)==18
        manifest.write_text(json.dumps(assets,indent=2))
    assets=json.loads(manifest.read_text())
    lookup={int(re.search(r'mouse-(\d+)',a['path'])[1]):a for a in assets}
    selected=list(map(int,sys.argv[1:])) or list(range(1,19))
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda m:extract(lookup[m]),selected))
