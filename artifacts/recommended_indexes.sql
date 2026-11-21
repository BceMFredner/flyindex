-- FlyIndex recommendation for the isolated experimental schema
CREATE INDEX IF NOT EXISTS fi_orders_customer_id_created_day ON orders (customer_id, created_day);
CREATE INDEX IF NOT EXISTS fi_items_product_id ON items (product_id);
CREATE INDEX IF NOT EXISTS fi_customers_region ON customers (region);
