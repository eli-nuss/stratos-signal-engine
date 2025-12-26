import psycopg2
from psycopg2.extras import RealDictCursor
import json

# DB Connection
DB_CONN_STR = "postgresql://postgres:stratosbrainpostgresdbpw@db.wfogbaipiqootjrsprde.supabase.co:5432/postgres"

def debug_db():
    conn = psycopg2.connect(DB_CONN_STR)
    cur = conn.cursor(cursor_factory=RealDictCursor)
    
    symbols = ['ASTI', 'AMPGW', 'BAYA', 'EQ']
    
    print(f"--- Debugging Symbols: {symbols} ---")
    
    # 1. Check equity_daily_prices
    placeholders = ','.join(['%s'] * len(symbols))
    cur.execute(f"SELECT symbol, date, close, volume FROM equity_daily_prices WHERE symbol IN ({placeholders}) ORDER BY date DESC LIMIT 10", symbols)
    prices = cur.fetchall()
    print(f"\n[equity_daily_prices] Found {len(prices)} records:")
    for p in prices:
        print(f"  {p['symbol']} Date={p['date']} Close={p['close']}")

    # 2. Check tokens
    cur.execute("SELECT * FROM tokens LIMIT 5")
    tokens = cur.fetchall()
    print(f"\n[tokens] Sample: {len(tokens)} records")
    for t in tokens:
        print(t)

    conn.close()

if __name__ == "__main__":
    debug_db()
