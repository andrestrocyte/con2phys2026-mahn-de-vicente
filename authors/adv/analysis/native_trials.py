"""Independently recover the original CSVs from the IBL ZIPs, using read-only HTTP."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import io
import re
import requests
import zipfile
import xml.etree.ElementTree as ET
from urllib.parse import urlsplit
ROOT=Path(__file__).resolve().parents[1]
PAGE='https://mchini.github.io/con2phys/how_to_participate.html'
DAV='https://quickshare.internationalbrainlab.org/public.php/webdav/py-files/'
class ZipRange(io.RawIOBase):
    def __init__(self,s,url,size):
        self.s,self.url,self.size,self.pos=s,url,size,0
    def seek(self,off,whence=0):
        self.pos=[0,self.pos,self.size][whence]+off
        if self.pos<0:raise OSError('invalid seek')
        return self.pos
    def tell(self):return self.pos
    def seekable(self):return True
    def read(self,n=-1):
        end=self.size if n==-1 else min(self.size,self.pos+n)
        if self.pos>=end:return b''
        with self.s.get(self.url,headers={'Range':f'bytes={self.pos}-{end-1}'},stream=True,timeout=45) as r:
            assert r.status_code==206 and int(r.headers['content-length'])==end-self.pos
            data=r.content
        self.pos=end
        return data

def main():
    html=requests.get(PAGE,timeout=30).text
    token=re.search(r'quickshare.internationalbrainlab.org/s/([A-Za-z0-9]+)/',html)[1]
    chars=re.search(r'String.fromCharCode\(([0-9,]+)\)',html)[1]
    auth=(token,''.join(chr(int(i)) for i in chars.split(',')))
    size={}
    listing=requests.request('PROPFIND',DAV,auth=auth,headers={'Depth':'1'},timeout=30)
    for e in ET.fromstring(listing.content):
        name=e.findtext('{DAV:}href').rsplit('/',1)[-1]
        if name.endswith('.zip'):size[name]=int(e.findtext('.//{DAV:}getcontentlength'))
    dest=ROOT/'source/trials';dest.mkdir(exist_ok=True)
    def fetch(item):
        name,n=item
        with requests.Session() as s:
            s.auth=auth
            with zipfile.ZipFile(ZipRange(s,DAV+name,n)) as z:
                entries=[x for x in z.namelist() if x.endswith('trial_data.csv') and not x.startswith('__MACOSX')]
                assert len(entries)==1
                data=z.read(entries[0])
                out=dest/f'm{int(name[:-4]):02d}.csv';out.write_bytes(data)
                if name=='1.zip':print([(x.filename,x.compress_type,x.file_size) for x in z.infolist()][:15])
                print(name,len(data),flush=True)
    with ThreadPoolExecutor(5) as pool:list(pool.map(fetch,size.items()))
if __name__=='__main__':main()
