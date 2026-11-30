"""Frozen second-stage study: parameter holdout on eight TPC-H-derived queries."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from datetime import date, timedelta
import hashlib
import itertools
import json
import numpy as np
from .config import ROOT

OUT = ROOT/'artifacts/research_v2'

@dataclass(frozen=True)
class StudyConfig:
    version: int = 1
    scales: tuple[float, ...] = (0.1, 0.3)
    seeds: tuple[int, ...] = (11, 23, 47, 71, 101)
    steps: int = 50_000
    max_indexes: int = 3
    budget_mb_at_sf01: float = 48.0
    train_banks: int = 4
    validation_banks: int = 2
    test_banks: int = 4
    ood_banks: int = 4
    train_per_bank: int = 32
    validation_per_bank: int = 16
    test_per_bank: int = 16
    ood_per_bank: int = 16
    physical_per_split_scale: int = 4
    physical_repeats: int = 3
    hybrid_k: int = 8
    storage_penalty: float = .02
    write_penalty: float = .25
    trace_windows: int = 6
    trace_queries_per_window: int = 12

    def dump(self):
        return asdict(self)

    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.dump(),sort_keys=True).encode()).hexdigest()[:16]

    def budget_bytes(self,scale):
        return self.budget_mb_at_sf01*(scale/.1)*2**20

@dataclass(frozen=True)
class ResearchIndex:
    table: str
    columns: tuple[str, ...]
    include: tuple[str, ...] = ()

    @property
    def name(self):
        return 'fr_'+self.table+'_'+'_'.join(self.columns)

    @property
    def ddl(self):
        suffix=' INCLUDE ('+', '.join(self.include)+')' if self.include else ''
        return f'CREATE INDEX {self.name} ON {self.table} ({", ".join(self.columns)})'+suffix

INDEXES=(
    ResearchIndex('lineitem',('l_shipdate',)),
    ResearchIndex('lineitem',('l_receiptdate',)),
    ResearchIndex('lineitem',('l_partkey',)),
    ResearchIndex('lineitem',('l_returnflag',)),
    ResearchIndex('lineitem',('l_shipdate','l_discount','l_quantity'),('l_extendedprice',)),
    ResearchIndex('lineitem',('l_shipmode','l_receiptdate'),('l_orderkey','l_commitdate','l_shipdate')),
    ResearchIndex('orders',('o_orderdate',)),
    ResearchIndex('orders',('o_custkey',)),
    ResearchIndex('orders',('o_orderdate','o_orderkey'),('o_custkey','o_shippriority','o_totalprice')),
    ResearchIndex('customer',('c_mktsegment',)),
    ResearchIndex('part',('p_brand','p_container','p_size')),
    ResearchIndex('lineitem',('l_returnflag','l_orderkey'),('l_extendedprice','l_discount')),
)
TABLES=('region','nation','supplier','customer','part','partsupp','orders','lineitem')
PRIMARY_KEYS={'region':('r_regionkey',),'nation':('n_nationkey',),'supplier':('s_suppkey',),'customer':('c_custkey',),'part':('p_partkey',),'partsupp':('ps_partkey','ps_suppkey'),'orders':('o_orderkey',),'lineitem':('l_orderkey','l_linenumber')}
QUERY_NUMBERS=(3,4,6,10,12,14,19,22)

def configuration_masks(max_indexes=3):
    return np.array([sum(1<<i for i in combo) for k in range(max_indexes+1) for combo in itertools.combinations(range(len(INDEXES)),k)],dtype=np.int32)

def bits(masks):
    return ((np.asarray(masks)[:,None]>>np.arange(len(INDEXES)))&1).astype(np.float32)

def query_bank(split,index):
    """TPC-H-derived templates; deterministic constants held out by bank.

    This is explicitly a subset with parameterized modifications, not an official
    TPC-H power/throughput run. Query text is shared identically across methods.
    """
    seed={'train':2001,'validation':3001,'test':4001,'ood':5001}[split]+index*31
    rng=np.random.default_rng(seed)
    start=date(1993,1,1)+timedelta(days=int(rng.integers(0,1200)))
    width=int(rng.integers(180,366) if split=='ood' else rng.integers(30,121))
    end=start+timedelta(days=width)
    year_end=start+timedelta(days=365)
    discount=float(rng.choice([.03,.05,.07,.09]));quantity=int(rng.integers(15,31))
    segment=str(rng.choice(['AUTOMOBILE','BUILDING','FURNITURE','HOUSEHOLD','MACHINERY']))
    modes=rng.choice(['AIR','FOB','MAIL','RAIL','REG AIR','SHIP','TRUCK'],2,replace=False)
    brands=[f'Brand#{int(rng.integers(1,6))}{int(rng.integers(1,6))}' for _ in range(3)]
    codes=[str(i) for i in rng.choice(np.arange(10,35),7,replace=False)]
    codes_sql=','.join("'"+s+"'" for s in codes)
    q3=f"""SELECT l_orderkey, sum(l_extendedprice*(1-l_discount)) AS revenue, o_orderdate, o_shippriority
FROM customer JOIN orders ON c_custkey=o_custkey JOIN lineitem ON l_orderkey=o_orderkey
WHERE c_mktsegment='{segment}' AND o_orderdate<DATE '{start}' AND l_shipdate>DATE '{start}'
GROUP BY l_orderkey,o_orderdate,o_shippriority ORDER BY revenue DESC,o_orderdate LIMIT 10"""
    q4=f"""SELECT o_orderpriority,count(*) AS order_count FROM orders
WHERE o_orderdate>=DATE '{start}' AND o_orderdate<DATE '{end}'
AND EXISTS(SELECT 1 FROM lineitem WHERE l_orderkey=o_orderkey AND l_commitdate<l_receiptdate)
GROUP BY o_orderpriority ORDER BY o_orderpriority"""
    q6=f"""SELECT sum(l_extendedprice*l_discount) AS revenue FROM lineitem
WHERE l_shipdate>=DATE '{start}' AND l_shipdate<DATE '{year_end}'
AND l_discount BETWEEN {discount-.01:.2f} AND {discount+.01:.2f} AND l_quantity<{quantity}"""
    q10=f"""SELECT c_custkey,c_name,sum(l_extendedprice*(1-l_discount)) AS revenue,c_acctbal,n_name,c_address,c_phone,c_comment
FROM customer JOIN orders ON c_custkey=o_custkey JOIN lineitem ON l_orderkey=o_orderkey JOIN nation ON c_nationkey=n_nationkey
WHERE o_orderdate>=DATE '{start}' AND o_orderdate<DATE '{end}' AND l_returnflag='R'
GROUP BY c_custkey,c_name,c_acctbal,c_phone,n_name,c_address,c_comment ORDER BY revenue DESC LIMIT 20"""
    q12=f"""SELECT l_shipmode,sum(CASE WHEN o_orderpriority IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS high_line_count,
sum(CASE WHEN o_orderpriority NOT IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END) AS low_line_count
FROM orders JOIN lineitem ON o_orderkey=l_orderkey
WHERE l_shipmode IN ('{modes[0]}','{modes[1]}') AND l_commitdate<l_receiptdate AND l_shipdate<l_commitdate
AND l_receiptdate>=DATE '{start}' AND l_receiptdate<DATE '{year_end}' GROUP BY l_shipmode ORDER BY l_shipmode"""
    q14=f"""SELECT 100.0*sum(CASE WHEN p_type LIKE 'PROMO%' THEN l_extendedprice*(1-l_discount) ELSE 0 END)/nullif(sum(l_extendedprice*(1-l_discount)),0) AS promo_revenue
FROM lineitem JOIN part ON l_partkey=p_partkey WHERE l_shipdate>=DATE '{start}' AND l_shipdate<DATE '{end}'"""
    q19=f"""SELECT sum(l_extendedprice*(1-l_discount)) AS revenue FROM lineitem JOIN part ON p_partkey=l_partkey
WHERE l_shipmode IN ('AIR','REG AIR') AND l_shipinstruct='DELIVER IN PERSON' AND (
(p_brand='{brands[0]}' AND p_container IN ('SM CASE','SM BOX','SM PACK','SM PKG') AND l_quantity BETWEEN 1 AND 11 AND p_size BETWEEN 1 AND 5) OR
(p_brand='{brands[1]}' AND p_container IN ('MED BAG','MED BOX','MED PKG','MED PACK') AND l_quantity BETWEEN 10 AND 20 AND p_size BETWEEN 1 AND 10) OR
(p_brand='{brands[2]}' AND p_container IN ('LG CASE','LG BOX','LG PACK','LG PKG') AND l_quantity BETWEEN 20 AND 30 AND p_size BETWEEN 1 AND 15))"""
    q22=f"""SELECT cntrycode,count(*) AS numcust,sum(c_acctbal) AS totacctbal FROM (
SELECT substring(c_phone FROM 1 FOR 2) AS cntrycode,c_acctbal FROM customer
WHERE substring(c_phone FROM 1 FOR 2) IN ({codes_sql}) AND c_acctbal>(SELECT avg(c_acctbal) FROM customer WHERE c_acctbal>0 AND substring(c_phone FROM 1 FOR 2) IN ({codes_sql}))
AND NOT EXISTS(SELECT 1 FROM orders WHERE o_custkey=c_custkey)) AS custsale GROUP BY cntrycode ORDER BY cntrycode"""
    queries=[q3,q4,q6,q10,q12,q14,q19,q22]
    return {'id':f'{split}_{index}','split':split,'index':index,'seed':seed,'queries':queries,'query_sha256':[hashlib.sha256(q.encode()).hexdigest() for q in queries], 'descriptors':[width/365,discount/.1,quantity/50], 'parameters':{'start':str(start),'end':str(end),'width_days':width,'discount':discount,'quantity':quantity,'segment':segment,'shipmodes':modes.tolist(),'brands':brands,'country_codes':codes}}

def banks(config):
    return [query_bank(split,i) for split in ('train','validation','test','ood') for i in range(getattr(config,split+'_banks'))]

def contexts(config,bank_list):
    records=[];features={}
    for split in ('train','validation','test','ood'):
        rng=np.random.default_rng({'train':901,'validation':902,'test':903,'ood':904}[split])
        per=getattr(config,split+'_per_bank')
        selected=[(bi,b) for bi,b in enumerate(bank_list) if b['split']==split]
        split_features=[]
        # Round-robin banks: first four test contexts span four parameter banks.
        for scale_index,scale in enumerate(config.scales):
            for repeat in range(per):
                for bi,b in selected:
                    weights=rng.dirichlet(np.full(8,.12 if split=='ood' else .6))
                    writes=float(rng.uniform(.35,.65) if split=='ood' else rng.uniform(0,.25))
                    vector=np.array([*weights,*b['descriptors'],scale/max(config.scales),writes],np.float32)
                    records.append({'split':split,'context':len(split_features),'scale_index':scale_index,'scale':scale,'bank_index':bi,'bank_id':b['id'],'weights':weights.tolist(),'write_fraction':writes})
                    split_features.append(vector)
        features[split]=np.asarray(split_features,np.float32)
    return features,records

def reward_matrix(config,records,costs,sizes):
    output={}
    for split in ('train','validation','test','ood'):
        rows=[]
        for r in records:
            if r['split']!=split:
                continue
            table=costs[r['scale_index'],r['bank_index']]
            w=np.asarray(r['weights'])
            baseline=float(table[0]@w)
            relative=(table@w)/baseline
            penalty=(config.storage_penalty+config.write_penalty*r['write_fraction'])*sizes[r['scale_index']]/config.budget_bytes(r['scale'])
            rows.append(1-relative-penalty)
        output[split]=np.asarray(rows,np.float32)
    return output
