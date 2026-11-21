from __future__ import annotations
import hashlib
import json
import os
import secrets
import subprocess
import time
from pathlib import Path
import numpy as np
import psycopg
from psycopg import sql
from .config import ROOT, save_json
from .workload import CANDIDATES, QUERIES, all_masks, mask_bits

PG = ROOT/'.runtime/pgsql'
CLUSTER = ROOT/'data/postgres'
CREDENTIALS = ROOT/'.runtime/database.json'

def run_pg(program, *args, check=True):
    env=os.environ.copy()
    env['PATH']=str(PG/'bin')+os.pathsep+env.get('PATH','')
    return subprocess.run([str(PG/'bin'/f'{program}.exe'),*map(str,args)],check=check, env=env, capture_output=True,text=True,encoding='utf-8',errors='replace', creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))

def credentials():
    if not CREDENTIALS.exists():
        save_json(CREDENTIALS, {'user':'flyindex','password':secrets.token_urlsafe(32),'database':'flyindex'})
    return json.loads(CREDENTIALS.read_text())

def connect(config, database=None):
    c=credentials()
    conn=psycopg.connect(host='127.0.0.1',port=config.port,dbname=database or c['database'],user=c['user'],password=c['password'],autocommit=True,prepare_threshold=None,connect_timeout=5)
    conn.execute('SET statement_timeout = 60000')
    conn.execute('SET max_parallel_workers_per_gather = 0')
    conn.execute('SET jit = off')
    return conn

def start(config):
    c=credentials()
    if not (PG/'bin/postgres.exe').exists():
        raise RuntimeError('PostgreSQL missing: run scripts/setup.ps1')
    if not (CLUSTER/'PG_VERSION').exists():
        pw=ROOT/'.tmp/initdb-password'
        pw.write_text(c['password'],encoding='ascii')
        try:
            result=run_pg('initdb','-D',CLUSTER,'-U',c['user'],'--pwfile',pw,'--auth-host=scram-sha-256','--auth-local=scram-sha-256','--encoding=UTF8','--locale=C')
            print(result.stdout,flush=True)
        finally:
            pw.unlink(missing_ok=True)
        with (CLUSTER/'postgresql.conf').open('a',encoding='ascii') as f:
            f.write(f"\n# FlyIndex isolated experiment\nlisten_addresses = '127.0.0.1'\nport = {config.port}\nshared_buffers = '256MB'\nwork_mem = '32MB'\nmaintenance_work_mem = '128MB'\nmax_connections = 20\nmax_wal_size = '512MB'\nmin_wal_size = '80MB'\njit = off\nmax_parallel_workers_per_gather = 0\nlogging_collector = off\n")
    status=run_pg('pg_ctl','-D',CLUSTER,'status',check=False)
    if status.returncode != 0:
        result=run_pg('pg_ctl','-D',CLUSTER,'-l',ROOT/'artifacts/postgres.log','-w','-t','60','start',check=False)
        if result.returncode and 'restricted token' in result.stderr:
            # pg_ctl cannot reduce an already restricted Windows sandbox token.
            # postgres itself runs correctly under that existing restricted token.
            log=(ROOT/'artifacts/postgres.log').open('ab')
            try:
                process=subprocess.Popen([str(PG/'bin/postgres.exe'),'-D',str(CLUSTER)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            finally:
                log.close()
            for _ in range(120):
                if process.poll() is not None:
                    raise RuntimeError('PostgreSQL exited; inspect artifacts/postgres.log')
                try:
                    with connect(config,'postgres'):
                        break
                except psycopg.OperationalError:
                    time.sleep(0.25)
            else:
                process.terminate()
                raise RuntimeError('PostgreSQL did not become ready')
        elif result.returncode:
            raise RuntimeError(result.stdout+'\n'+result.stderr)
        print(result.stdout,flush=True)
    with connect(config,'postgres') as conn:
        if not conn.execute('SELECT 1 FROM pg_database WHERE datname=%s',(c['database'],)).fetchone():
            conn.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(c['database'])))
    with connect(config) as conn:
        conn.execute('CREATE EXTENSION IF NOT EXISTS hypopg')
        vendor=ROOT/'data/vendor/index_advisor'
        for path in vendor.glob('*.sql'):
            (PG/'share/extension'/path.name).write_bytes(path.read_bytes())
        (PG/'share/extension/index_advisor.control').write_bytes((vendor/'index_advisor.control').read_bytes())
        conn.execute("CREATE EXTENSION IF NOT EXISTS index_advisor VERSION '0.2.1'")
        print(conn.execute('SELECT version()').fetchone()[0],flush=True)

def stop(config):
    if (CLUSTER/'PG_VERSION').exists():
        r=run_pg('pg_ctl','-D',CLUSTER,'-w','-m','fast','stop',check=False)
        print(r.stdout or r.stderr,flush=True)

def initialize_data(config, force=False):
    with connect(config) as conn:
        conn.execute('CREATE TABLE IF NOT EXISTS flyindex_meta (key text PRIMARY KEY, value jsonb NOT NULL)')
        old=conn.execute("SELECT value FROM flyindex_meta WHERE key='dataset'").fetchone()
        expected={'rows':config.rows,'seed':20261115,'schema_version':1}
        if old and old[0]==expected and not force:
            print('Dataset already matches configuration',flush=True)
            return
        # Only ever replace the three tables owned by this isolated experimental database.
        for name in ('items','orders','customers'):
            conn.execute(sql.SQL('DROP TABLE IF EXISTS {} CASCADE').format(sql.Identifier(name)))
        conn.execute('SELECT setseed(0.314159)')
        conn.execute('CREATE TABLE customers(id integer PRIMARY KEY, region integer NOT NULL, balance double precision NOT NULL)')
        conn.execute('CREATE TABLE orders(id integer PRIMARY KEY, customer_id integer NOT NULL REFERENCES customers(id), created_day integer NOT NULL, status integer NOT NULL, total double precision NOT NULL, payload text NOT NULL)')
        conn.execute('CREATE TABLE items(id integer PRIMARY KEY, order_id integer NOT NULL REFERENCES orders(id), product_id integer NOT NULL, quantity integer NOT NULL)')
        n=config.rows; customers=max(1000,n//10)
        conn.execute('INSERT INTO customers SELECT i, floor(random()*20)::int, random()*10000 FROM generate_series(1,%s) i',(customers,))
        conn.execute("INSERT INTO orders SELECT i, 1+floor(power(random(),1.6)*%s)::int, floor(random()*1095)::int, CASE WHEN random()<0.04 THEN 4 ELSE floor(random()*4)::int END, 10+random()*1000, repeat(md5(i::text),2) FROM generate_series(1,%s) i",(customers,n))
        conn.execute('INSERT INTO items SELECT i, 1+floor(random()*%s)::int, 1+floor(power(random(),1.3)*10000)::int, 1+floor(random()*8)::int FROM generate_series(1,%s) i',(n,n*3))
        for name in ('customers','orders','items'):
            conn.execute(sql.SQL('VACUUM (ANALYZE) {}').format(sql.Identifier(name)))
        conn.execute("INSERT INTO flyindex_meta VALUES ('dataset',%s) ON CONFLICT (key) DO UPDATE SET value=EXCLUDED.value",(json.dumps(expected),))
        save_json(ROOT/'artifacts/dataset.json', {'specification':expected,'customers':customers,'items':n*3,'postgres':conn.execute('SELECT version()').fetchone()[0], 'table_sizes':conn.execute("SELECT relname, pg_total_relation_size(oid) FROM pg_class WHERE relname IN ('customers','orders','items')").fetchall()})
        print(f'Dataset ready: {customers:,} customers, {n:,} orders, {n*3:,} items',flush=True)

def set_physical_mask(conn, mask):
    for i,c in enumerate(CANDIDATES):
        exists=bool(conn.execute('SELECT to_regclass(%s)',(c.name,)).fetchone()[0])
        needed=bool(mask & (1<<i))
        if exists and not needed:
            conn.execute(sql.SQL('DROP INDEX {}').format(sql.Identifier(c.name)))
        elif needed and not exists:
            conn.execute(c.ddl)

def advisor_suggestions(config):
    rows=[]
    with connect(config) as conn:
        set_physical_mask(conn,0)
        for name,query in QUERIES:
            t=time.perf_counter()
            r=conn.execute('SELECT * FROM index_advisor(%s)',(query,)).fetchone()
            if r[-1]:
                raise RuntimeError(f'Supabase advisor failed on {name}: {r[-1]}')
            statements=r[-2]
            matches=[]
            for i,c in enumerate(CANDIDATES):
                for statement in statements:
                    normalized=statement.replace('"','').replace('public.','').lower()
                    if f' on {c.table} ' in normalized and '('+', '.join(c.columns)+')' in normalized:
                        matches.append(i); break
            rows.append({'query':name,'statements':statements,'matched_candidates':matches,'cost_before':float(r[2]),'cost_after':float(r[3]),'seconds':time.perf_counter()-t})
    save_json(ROOT/'artifacts/supabase_advisor.json',rows)
    return rows

def collect_costs(config):
    path=ROOT/'artifacts/cache'/f'costs-{config.rows}-{config.max_indexes}-{config.budget_mb}.npz'
    if path.exists():
        print('Using cached PostgreSQL costs',flush=True)
        with np.load(path) as a:
            return {k:a[k] for k in a.files}
    masks=all_masks(max_indexes=config.max_indexes)
    costs=[]; sizes=[]; kept=[]
    with connect(config) as conn:
        set_physical_mask(conn,0)
        for position, mask in enumerate(masks):
            conn.execute('SELECT hypopg_reset()')
            size=0
            for i,c in enumerate(CANDIDATES):
                if mask & (1<<i):
                    oid=conn.execute('SELECT indexrelid FROM hypopg_create_index(%s)',(c.ddl,)).fetchone()[0]
                    size+=int(conn.execute('SELECT hypopg_relation_size(%s)',(oid,)).fetchone()[0])
            if size>config.budget_mb*2**20:
                continue
            row=[]
            for _,query in QUERIES:
                plan=conn.execute('EXPLAIN (FORMAT JSON) '+query).fetchone()[0][0]
                row.append(float(plan['Plan']['Total Cost']))
            costs.append(row); sizes.append(size); kept.append(int(mask))
            if position%15==0:
                print(f'Optimizer configurations {position+1}/{len(masks)}',flush=True)
        conn.execute('SELECT hypopg_reset()')
    result={'costs':np.asarray(costs,dtype=np.float64),'sizes':np.asarray(sizes,dtype=np.float64),'masks':np.asarray(kept,dtype=np.int32)}
    np.savez_compressed(path,**result)
    save_json(ROOT/'artifacts/candidate_space.json',{'candidates':[{'id':i,'ddl':c.ddl} for i,c in enumerate(CANDIDATES)],'masks':kept,'sizes_bytes':sizes,'costs':costs,'queries':[{'name':n,'sql':q} for n,q in QUERIES]})
    return result
