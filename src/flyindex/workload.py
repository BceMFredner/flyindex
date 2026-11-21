from __future__ import annotations
from dataclasses import dataclass
import itertools
import numpy as np

@dataclass(frozen=True)
class Candidate:
    table: str
    columns: tuple[str, ...]

    @property
    def name(self):
        return 'fi_' + self.table + '_' + '_'.join(self.columns)

    @property
    def ddl(self):
        return f'CREATE INDEX {self.name} ON {self.table} ({", ".join(self.columns)})'

CANDIDATES = (
    Candidate('orders', ('customer_id',)),
    Candidate('orders', ('created_day',)),
    Candidate('orders', ('status',)),
    Candidate('orders', ('customer_id','created_day')),
    Candidate('orders', ('status','created_day')),
    Candidate('items', ('product_id',)),
    Candidate('items', ('order_id',)),
    Candidate('customers', ('region',)),
)

QUERIES = (
    ('customer_orders', 'SELECT sum(total) FROM orders WHERE customer_id=42'),
    ('recent_orders', 'SELECT sum(total) FROM orders WHERE created_day >= 1065'),
    ('rare_status', 'SELECT sum(total) FROM orders WHERE status=4'),
    ('region_join', 'SELECT sum(o.total) FROM customers c JOIN orders o ON o.customer_id=c.id WHERE c.region=3'),
    ('product_items', 'SELECT sum(quantity) FROM items WHERE product_id=123'),
    ('customer_recent', 'SELECT sum(total) FROM orders WHERE customer_id=42 AND created_day>=730'),
    ('order_items', 'SELECT sum(quantity) FROM items WHERE order_id=1234'),
    ('status_recent', 'SELECT sum(total) FROM orders WHERE status=4 AND created_day>=1000'),
    ('region_customers', 'SELECT sum(balance) FROM customers WHERE region=3'),
    ('region_status_join', 'SELECT sum(o.total) FROM customers c JOIN orders o ON o.customer_id=c.id WHERE c.region=3 AND o.status=4'),
    ('scan_aggregate', 'SELECT status, sum(total) FROM orders GROUP BY status'),
    ('date_range', 'SELECT sum(total) FROM orders WHERE created_day BETWEEN 500 AND 510'),
)

def all_masks(n=len(CANDIDATES), max_indexes=3):
    return np.array([sum(1 << i for i in combo) for k in range(max_indexes+1) for combo in itertools.combinations(range(n),k)], dtype=np.int32)

def mask_bits(masks):
    return ((np.asarray(masks)[:,None] >> np.arange(len(CANDIDATES))) & 1).astype(np.float32)

def make_contexts(config):
    """Independent workload mixtures; OOD uses unseen Dirichlet concentration + writes."""
    splits={}
    for split, count, seed in [('train',config.train_contexts,1001),('validation',config.validation_contexts,1002),('test',config.test_contexts,1003),('ood',config.ood_contexts,1004)]:
        rng=np.random.default_rng(seed)
        alpha=0.12 if split=='ood' else 0.6
        weights=rng.dirichlet(np.full(len(QUERIES),alpha), count)
        writes=rng.uniform(0.35,0.65,count) if split=='ood' else rng.uniform(0.0,0.25,count)
        splits[split]=np.column_stack([weights,writes]).astype(np.float32)
    return splits

def rewards(contexts, costs, sizes, config):
    weights=contexts[:,:len(QUERIES)]
    base=weights @ costs[0]
    relative=(weights @ costs.T)/np.maximum(base[:,None],1e-12)
    size_fraction=sizes/(config.budget_mb*2**20)
    penalties=(config.storage_penalty + config.write_penalty*contexts[:,-1,None])*size_fraction[None,:]
    return (1-relative-penalties).astype(np.float32)
