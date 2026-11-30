"""Isolated TPC-H-derived study databases; never changes the original database."""
from __future__ import annotations
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from psycopg import sql
from .config import Config, ROOT, save_json
from .database import connect, credentials
from .research_workload import OUT, INDEXES, TABLES, PRIMARY_KEYS, configuration_masks, bits

def database_name(scale):
    return 'flyindex_research_sf'+str(scale).replace('.','_')

def study_connect(scale):
    conn=connect(Config(),database_name(scale))
    conn.execute('SET statement_timeout = 180000')
    return conn

def prepare_dataset(scale):
    import duckdb
    folder=ROOT/'data/research_v2';folder.mkdir(parents=True,exist_ok=True)
    extension_dir=ROOT/'.cache/duckdb_extensions';extension_dir.mkdir(parents=True,exist_ok=True)
    dbname=database_name(scale)
    with connect(Config(),'postgres') as conn:
        if not conn.execute('SELECT 1 FROM pg_database WHERE datname=%s',(dbname,)).fetchone():
            conn.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(dbname)))
    with study_connect(scale) as pg:
        pg.execute('CREATE EXTENSION IF NOT EXISTS hypopg')
        pg.execute("CREATE EXTENSION IF NOT EXISTS index_advisor VERSION '0.2.1'")
        pg.execute('CREATE TABLE IF NOT EXISTS flyindex_research_meta (key text PRIMARY KEY,value jsonb NOT NULL)')
        expected={'generator':'duckdb-tpch','duckdb':duckdb.__version__,'scale':scale,'schema_version':1,'primary_keys':True,'foreign_keys':True}
        old=pg.execute("SELECT value FROM flyindex_research_meta WHERE key='dataset'").fetchone()
        if old:
            if old[0]!=expected:
                raise RuntimeError(f'Existing {dbname} has a different specification; use a new database name')
            print(f'{dbname}: dataset cache ready',flush=True)
        else:
            db=duckdb.connect(str(folder/(dbname+'.duckdb')),config={'extension_directory':str(extension_dir),'threads':'4','temp_directory':str(ROOT/'.tmp/duckdb')})
            try:
                db.execute('INSTALL tpch');db.execute('LOAD tpch')
                if not db.execute("SELECT count(*) FROM information_schema.tables WHERE table_name='lineitem'").fetchone()[0]:
                    print(f'Generating TPC-H SF={scale}',flush=True)
                    db.execute(f'CALL dbgen(sf={scale})')
                for table in TABLES:
                    columns=db.execute('DESCRIBE '+table).fetchall()
                    ddl=', '.join(f'"{name}" {dtype}'+(' NOT NULL' if nullable=='NO' else '') for name,dtype,nullable,*_ in columns)
                    pg.execute(f'CREATE TABLE IF NOT EXISTS {table} ({ddl})')
                    # A transaction per table makes failed imports resumable.
                    if not pg.execute(f'SELECT EXISTS(SELECT 1 FROM {table})').fetchone()[0]:
                        path=folder/(dbname+'-'+table+'.csv')
                        quoted=str(path.resolve()).replace('\\','/').replace("'","''")
                        db.execute(f"COPY {table} TO '{quoted}' (FORMAT CSV, HEADER FALSE, NULL '\\N')")
                        try:
                            with pg.transaction(),pg.cursor() as cursor:
                                with cursor.copy(f"COPY {table} FROM STDIN WITH (FORMAT CSV, NULL '\\N')") as transfer:
                                    with path.open('rb') as source:
                                        while chunk:=source.read(1024*1024):
                                            transfer.write(chunk)
                        finally:
                            path.unlink(missing_ok=True)
                    pk=PRIMARY_KEYS[table]
                    if not pg.execute('SELECT 1 FROM pg_constraint WHERE conname=%s',(table+'_pkey',)).fetchone():
                        pg.execute(f'ALTER TABLE {table} ADD PRIMARY KEY ({", ".join(pk)})')
                    print(f'{dbname}: loaded {table}',flush=True)
                links=[('nation','n_regionkey','region','r_regionkey'),('supplier','s_nationkey','nation','n_nationkey'),('customer','c_nationkey','nation','n_nationkey'),('partsupp','ps_partkey','part','p_partkey'),('partsupp','ps_suppkey','supplier','s_suppkey'),('orders','o_custkey','customer','c_custkey'),('lineitem','l_orderkey','orders','o_orderkey'),('lineitem','l_partkey','part','p_partkey'),('lineitem','l_suppkey','supplier','s_suppkey')]
                for table,column,target,key in links:
                    name=table+'_'+column+'_fkey'
                    if not pg.execute('SELECT 1 FROM pg_constraint WHERE conname=%s',(name,)).fetchone():
                        pg.execute(f'ALTER TABLE {table} ADD CONSTRAINT {name} FOREIGN KEY ({column}) REFERENCES {target} ({key})')
                for table in TABLES:
                    pg.execute(f'VACUUM (ANALYZE) {table}')
                pg.execute("INSERT INTO flyindex_research_meta VALUES ('dataset',%s) ON CONFLICT(key) DO UPDATE SET value=EXCLUDED.value",(json.dumps(expected),))
            finally:
                db.close()
        counts={t:int(pg.execute(f'SELECT count(*) FROM {t}').fetchone()[0]) for t in TABLES}
        metadata={**expected,'database':dbname,'rows':counts,'postgres':pg.execute('SELECT version()').fetchone()[0],'database_bytes':int(pg.execute('SELECT pg_database_size(current_database())').fetchone()[0]),'constraints':int(pg.execute("SELECT count(*) FROM pg_constraint WHERE contype IN ('p','f') AND connamespace='public'::regnamespace").fetchone()[0])}
        save_json(OUT/f'dataset-{scale}.json',metadata)
        return metadata

def set_indexes(conn,mask):
    """Only research-owned fr_* indexes are touched."""
    for i,index in enumerate(INDEXES):
        exists=bool(conn.execute('SELECT to_regclass(%s)',(index.name,)).fetchone()[0])
        if exists and not mask&(1<<i):
            conn.execute(sql.SQL('DROP INDEX {}').format(sql.Identifier(index.name)))
        elif mask&(1<<i) and not exists:
            conn.execute(index.ddl)

class Planner:
    def __init__(self,conn,queries):
        self.conn=conn
        self.queries=queries
        self.cache={}
        self.requests=0
        self.explain_calls=0
        self.seconds=0.0

    def hide_physical(self):
        self.conn.execute('SELECT hypopg_unhide_all_indexes()')
        for index in INDEXES:
            row=self.conn.execute('SELECT to_regclass(%s)::oid',(index.name,)).fetchone()[0]
            if row:
                self.conn.execute('SELECT hypopg_hide_index(%s)',(row,))

    def costs(self,mask):
        self.requests+=1
        mask=int(mask)
        if mask in self.cache:
            return self.cache[mask]
        start=time.perf_counter()
        self.conn.execute('SELECT hypopg_reset()')
        for i,index in enumerate(INDEXES):
            if mask&(1<<i):
                self.conn.execute('SELECT hypopg_create_index(%s)',(index.ddl,))
        costs=[]
        for query in self.queries:
            plan=self.conn.execute('EXPLAIN (FORMAT JSON) '+query).fetchone()[0][0]
            costs.append(float(plan['Plan']['Total Cost']))
            self.explain_calls+=1
        self.cache[mask]=np.asarray(costs,np.float64)
        self.seconds+=time.perf_counter()-start
        return self.cache[mask]

    def close(self):
        self.conn.execute('SELECT hypopg_reset()')
        self.conn.execute('SELECT hypopg_unhide_all_indexes()')

def collect_tables(config,bank_list):
    cache=OUT/'cache';cache.mkdir(exist_ok=True)
    all_masks=configuration_masks(config.max_indexes)
    index_sizes=[]
    for scale in config.scales:
        with study_connect(scale) as conn:
            set_indexes(conn,0)
            sizes=[]
            for index in INDEXES:
                conn.execute('SELECT hypopg_reset()')
                oid=conn.execute('SELECT indexrelid FROM hypopg_create_index(%s)',(index.ddl,)).fetchone()[0]
                sizes.append(float(conn.execute('SELECT hypopg_relation_size(%s)',(oid,)).fetchone()[0]))
            conn.execute('SELECT hypopg_reset()')
            index_sizes.append(sizes)
    index_sizes=np.asarray(index_sizes,np.float64)
    totals=index_sizes @ bits(all_masks).T
    feasible=np.all(totals<=np.array([config.budget_bytes(s) for s in config.scales])[:,None],axis=0)
    masks=all_masks[feasible];sizes=totals[:,feasible]
    print(f'Common action catalog: {len(masks)}/{len(all_masks)} configurations; {len(INDEXES)} candidates',flush=True)
    signature=hashlib.sha256(json.dumps({'config':config.dump(),'banks':bank_list,'ddls':[i.ddl for i in INDEXES],'masks':masks.tolist(),'sizes':sizes.tolist()},sort_keys=True).encode()).hexdigest()
    blocks=[];timings=[]
    for si,scale in enumerate(config.scales):
        scale_blocks=[]
        with study_connect(scale) as conn:
            for bi,bank in enumerate(bank_list):
                path=cache/f'costs-{signature[:16]}-{scale}-{bank["id"]}.npz'
                if path.exists():
                    with np.load(path) as saved:
                        scale_blocks.append(saved['costs']);timings.append(json.loads(str(saved['timing'])))
                    print(f'Planner cache SF={scale}/{bank["id"]}',flush=True)
                    continue
                planner=Planner(conn,bank['queries'])
                rows=[]
                try:
                    for ai,mask in enumerate(masks):
                        rows.append(planner.costs(mask))
                        if ai%75==0:
                            print(f'Planner SF={scale}/{bank["id"]}: {ai+1}/{len(masks)}',flush=True)
                finally:
                    planner.close()
                array=np.asarray(rows,np.float64)
                timing={'scale':scale,'bank':bank['id'],'seconds':planner.seconds,'explain_calls':planner.explain_calls,'configurations':len(masks)}
                np.savez_compressed(path,costs=array,timing=json.dumps(timing))
                scale_blocks.append(array);timings.append(timing)
        blocks.append(scale_blocks)
    result={'costs':np.asarray(blocks),'sizes':sizes,'masks':masks,'index_sizes':index_sizes,'signature':signature}
    np.savez_compressed(OUT/'planner_tables.npz',costs=result['costs'],sizes=sizes,masks=masks,index_sizes=index_sizes)
    save_json(OUT/'planner_collection.json',{'signature':signature,'measurements':timings})
    save_json(OUT/'catalog.json',{'indexes':[{'id':i,'ddl':idx.ddl,'include':list(idx.include)} for i,idx in enumerate(INDEXES)],'masks':masks.tolist(),'estimated_sizes_bytes':sizes.tolist(),'single_index_sizes_bytes':index_sizes.tolist()})
    return result

def supabase_suggestions(config,bank_list):
    path=OUT/'supabase.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    suggestions=[]
    for si,scale in enumerate(config.scales):
        with study_connect(scale) as conn:
            set_indexes(conn,0)
            for bi,bank in enumerate(bank_list):
                for qi,query in enumerate(bank['queries']):
                    start=time.perf_counter()
                    row=conn.execute('SELECT * FROM index_advisor(%s)',(query,)).fetchone()
                    if row[-1]:
                        raise RuntimeError(f'Supabase {scale}/{bank["id"]}/{qi}: {row[-1]}')
                    matched=[]
                    for ii,index in enumerate(INDEXES):
                        for statement in row[4]:
                            normalized=statement.replace('"','').replace('public.','').lower()
                            if f' on {index.table} ' in normalized and '('+', '.join(index.columns)+')' in normalized and not index.include:
                                matched.append(ii)
                    suggestions.append({'scale_index':si,'bank_index':bi,'query_index':qi,'statements':row[4],'matched':matched,'cost_before':float(row[2]),'cost_after':float(row[3]),'seconds':time.perf_counter()-start})
        print(f'Supabase SF={scale} complete',flush=True)
    save_json(path,suggestions)
    return suggestions
