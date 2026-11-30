from __future__ import annotations
import argparse
from dataclasses import replace
import json
import platform
import shutil
import sys
from .config import ROOT, Config, directories

def main():
    p=argparse.ArgumentParser(description='FlyWire brain RL for PostgreSQL index selection')
    p.add_argument('--config',help='JSON configuration; defaults to the last experiment or built-in defaults')
    p.add_argument('--rows',type=int)
    p.add_argument('--steps',type=int)
    sub=p.add_subparsers(dest='command',required=True)
    for name in ('doctor','start-db','stop-db','prepare','encode','run','report'):
        sub.add_parser(name)
    rec=sub.add_parser('recommend');rec.add_argument('workload',nargs='?',default='workloads/example.json');rec.add_argument('--apply',action='store_true')
    rec.add_argument('--solver',choices=['event','dense'],default='event',help='Synaptic propagation operator; event is the accelerated version')
    rec.add_argument('--verify-topk',type=int,default=0,help='Verify at least two ranked configurations using live HypoPG; 0 disables verification')
    study=sub.add_parser('research',help='Isolated TPC-H-derived research V2; preserves original artifacts')
    study.add_argument('stage',nargs='?',default='run',choices=['run','prepare','encode','train','evaluate','measure','dynamic','report'])
    args=p.parse_args()
    directories()
    if args.command=='research':
        from .research import run
        run(args.stage)
        return
    path=__import__('pathlib').Path(args.config) if args.config else ROOT/'artifacts/config.json'
    values=json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else {}
    if 'seeds' in values:
        values['seeds']=tuple(values['seeds'])
    c=Config(**values)
    overrides={k:getattr(args,k) for k in ('rows','steps') if getattr(args,k) is not None}
    c=replace(c,**overrides)
    if c.rows<10000 or c.steps<500:
        p.error('Use at least 10000 orders and 500 training episodes')
    if args.command=='doctor':
        import importlib.metadata
        info={'python':sys.version,'platform':platform.platform(),'root':str(ROOT),'free_gib':{str(ROOT.anchor):round(shutil.disk_usage(ROOT).free/2**30,2)},'postgres_installed':(ROOT/'.runtime/pgsql/bin/postgres.exe').exists(),'connectome_installed':(ROOT/'data/connectome/source.json').exists(),'models':[p.name for p in (ROOT/'artifacts/models').glob('*.zip')],'versions':{p:importlib.metadata.version(p) for p in ('numpy','scipy','torch','stable-baselines3','psycopg')}}
        print(json.dumps(info,ensure_ascii=False,indent=2))
    elif args.command=='start-db':
        from .database import start
        start(c)
    elif args.command=='stop-db':
        from .database import stop
        stop(c)
    elif args.command=='prepare':
        from .database import start,initialize_data,advisor_suggestions,collect_costs
        start(c);initialize_data(c);advisor_suggestions(c);collect_costs(c)
    elif args.command=='encode':
        from .brain import make_features
        from .workload import make_contexts
        contexts=make_contexts(c)
        for v in ('flywire','shuffled','disconnected'):
            make_features(c,contexts,v)
    elif args.command=='run':
        from .experiment import run
        run(c)
    elif args.command=='report':
        from .report import generate_report
        from .config import save_json
        result=generate_report(c)
        save_json(ROOT/'artifacts/summary.json',result)
        print(json.dumps(result,ensure_ascii=False,indent=2))
    elif args.command=='recommend':
        from .deployment import recommend
        from pathlib import Path
        if args.apply or args.verify_topk:
            from .database import start
            start(c)
        workload=json.loads(Path(args.workload).read_text(encoding='utf-8-sig'))
        recommend(c,workload,apply=args.apply,propagation=args.solver,verify_topk=args.verify_topk)

if __name__=='__main__':
    main()
