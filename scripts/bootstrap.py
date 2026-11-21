"""Project-local Windows installation. All downloads/caches stay on the project drive."""
from __future__ import annotations
import argparse
import base64
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / '.cache'
RUNTIME = ROOT / '.runtime'
DATA = ROOT / 'data' / 'connectome'
PG_URL = 'https://get.enterprisedb.com/postgresql/postgresql-17.11-3-windows-x64-binaries.zip'
PG_SHA256 = '4b8db0930c38f6ef845db919551dedda3b6b845aeb0927b3d79a6e8e9e4537cf'
HYPO_URL = 'https://github.com/user-attachments/files/29232287/pgSQL17.hypopg.1.4.3.binary.zip'
HYPO_SHA256 = 'a80cd7ce759ebf790f4c8fa2a069b95821469c3285ca2e413984b90636d1ff91'
PINNED_COMMITS = {
    'philshiu/Drosophila_brain_model': '91bdd1e7dcf193f3e7ca5a8933497fcef63b7960',
    'supabase/index_advisor': 'a6c959599357605cfdf262f96d30810b3201aa91',
}

def api(url):
    import requests
    r = requests.get(url, headers={'User-Agent': 'flyindex-research'}, timeout=(15,60))
    r.raise_for_status()
    return r.json()

def download(url, path, sha256=None):
    import requests
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and (sha256 is None or hashlib.sha256(path.read_bytes()).hexdigest() == sha256):
        return path
    for attempt in range(4):
        try:
            part = path.with_suffix(path.suffix + '.part')
            with requests.get(url, headers={'User-Agent':'flyindex-research'}, timeout=(15,60), stream=True) as r, part.open('wb') as f:
                r.raise_for_status()
                for chunk in r.iter_content(1024 * 1024):
                    f.write(chunk)
            digest = hashlib.sha256(part.read_bytes()).hexdigest()
            if sha256 and digest != sha256:
                raise ValueError(f'Checksum mismatch for {path.name}: {digest}')
            part.replace(path)
            print(f'Downloaded {path.name}: {path.stat().st_size / 2**20:.1f} MiB; sha256={digest}', flush=True)
            return path
        except Exception as exc:
            print(f'Retry {attempt+1}: {path.name}: {exc}', flush=True)
            if attempt == 3:
                raise
            time.sleep(2)

def github_files(repo, names, destination):
    destination.mkdir(parents=True, exist_ok=True)
    lock = destination / 'source.json'
    commit = json.loads(lock.read_text())['commit'] if lock.exists() else PINNED_COMMITS[repo]
    records = []
    for name in names:
        path = destination / name
        if not path.exists():
            obj = api(f'https://api.github.com/repos/{repo}/contents/{name}?ref={commit}')
            if obj.get('content') and obj.get('encoding') == 'base64':
                path.write_bytes(base64.b64decode(obj['content']))
            else:
                download(f'https://raw.githubusercontent.com/{repo}/{commit}/{name}', path)
        records.append({'file':name, 'sha256':hashlib.sha256(path.read_bytes()).hexdigest(), 'bytes':path.stat().st_size})
    lock.write_text(json.dumps({'repository':repo,'commit':commit,'files':records},indent=2))
    print(f'Pinned {repo}@{commit}', flush=True)

def postgres():
    if not (RUNTIME / 'pgsql/bin/postgres.exe').exists():
        archive = download(PG_URL, CACHE / 'postgresql.zip', PG_SHA256)
        with zipfile.ZipFile(archive) as z:
            # Skip pgAdmin, documentation and debug symbols; retain server, extensions, DLLs.
            names = [n for n in z.namelist() if n.startswith(('pgsql/bin/', 'pgsql/lib/', 'pgsql/share/', 'pgsql/include/')) and not n.endswith('.pdb')]
            z.extractall(RUNTIME, members=names)
    archive = download(HYPO_URL, CACHE / 'hypopg.zip', HYPO_SHA256)
    manifest = []
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            p = Path(name)
            if p.name == 'hypopg.dll':
                dest = RUNTIME / 'pgsql/lib/hypopg.dll'
            elif p.name.startswith('hypopg') and p.suffix in ('.control','.sql'):
                dest = RUNTIME / 'pgsql/share/extension' / p.name
            else:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(name))
            manifest.append({'file':str(dest.relative_to(ROOT)),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()})
    (RUNTIME / 'sources.json').write_text(json.dumps({'postgres':{'url':PG_URL,'sha256':PG_SHA256},'hypopg':{'url':HYPO_URL,'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'files':manifest}},indent=2))
    print('PostgreSQL + HypoPG ready', flush=True)

def sources():
    github_files('philshiu/Drosophila_brain_model', ['Completeness_783.csv','Connectivity_783.parquet','model.py','Readme.md','LICENSE'], DATA)
    github_files('supabase/index_advisor', ['LICENSE','index_advisor.control','index_advisor--0.1.0.sql','index_advisor--0.1.0--0.1.1.sql','index_advisor--0.1.1--0.1.2.sql','index_advisor--0.1.2--0.2.0.sql','index_advisor--0.2.0--0.2.1.sql'], ROOT / 'data' / 'vendor' / 'index_advisor')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--assets-only',action='store_true'); args=p.parse_args()
    for path in (CACHE,RUNTIME,DATA,ROOT/'.tmp'):
        path.mkdir(parents=True,exist_ok=True)
    os.environ.update(TEMP=str(ROOT/'.tmp'), TMP=str(ROOT/'.tmp'), PIP_CACHE_DIR=str(CACHE/'pip'))
    free=shutil.disk_usage(ROOT).free / 2**30
    if free < 6:
        raise SystemExit(f'Need at least 6 GiB free on project drive, available {free:.1f}')
    if not args.assets_only:
        python=ROOT/'.venv/Scripts/python.exe'
        if not python.exists():
            subprocess.run([sys.executable,'-m','venv',str(ROOT/'.venv')],check=True)
        lock=ROOT/'requirements.lock.txt'
        if lock.exists():
            subprocess.run([str(python),'-m','pip','install','-r',str(lock),'--extra-index-url','https://download.pytorch.org/whl/cpu'],check=True,cwd=ROOT)
        else:
            subprocess.run([str(python),'-m','pip','install','torch==2.9.1','--index-url','https://download.pytorch.org/whl/cpu'],check=True)
            subprocess.run([str(python),'-m','pip','install','-e',str(ROOT)+'[dev]'],check=True)
            result=subprocess.check_output([str(python),'-m','pip','freeze','--exclude-editable'],text=True)
            lock.write_text(result+'\n-e .\n')
        # Asset downloading runs inside the environment where requests was installed.
        subprocess.run([str(python),str(Path(__file__).resolve()),'--assets-only'],check=True,cwd=ROOT)
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(postgres),pool.submit(sources)]
        for f in futures:
            f.result()

if __name__ == '__main__':
    main()
