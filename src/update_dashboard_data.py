import json
import os
import psycopg2
from psycopg2.extras import RealDictCursor
from datetime import datetime

# Database connection parameters
DB_CONN_STR = "postgresql://postgres:stratosbrainpostgresdbpw@db.wfogbaipiqootjrsprde.supabase.co:5432/postgres"

def get_db_connection():
    return psycopg2.connect(DB_CONN_STR)

def update_signals_json():
    # Load existing signals
    input_path = "/home/ubuntu/stratos-dashboard/client/public/data/signals.json"
    with open(input_path, 'r') as f:
        data = json.load(f)
    
    signals = data['signals']
    symbols = [s['symbol'] for s in signals]
    
    print(f"Updating {len(symbols)} signals with fundamental data from legacy tables...")
    
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            # 1. Fetch Equity Data (Price, Volume, Change)
            # We need to get the latest 2 records for each symbol to calculate change
            placeholders = ','.join(['%s'] * len(symbols))
            
            # Get latest date available for each symbol
            query_latest_prices = f"""
                WITH RankedPrices AS (
                    SELECT 
                        symbol, 
                        date, 
                        close, 
                        volume,
                        ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY date DESC) as rn
                    FROM equity_daily_prices
                    WHERE symbol IN ({placeholders})
                )
                SELECT symbol, date, close, volume
                FROM RankedPrices
                WHERE rn <= 2
            """
            
            cur.execute(query_latest_prices, symbols)
            price_rows = cur.fetchall()
            
            # Organize by symbol
            price_map = {}
            for row in price_rows:
                sym = row['symbol']
                if sym not in price_map:
                    price_map[sym] = []
                price_map[sym].append(row)
            
            # 2. Fetch Crypto Data (Tokens table for names)
            # We'll assume symbols not in equity_daily_prices might be crypto
            # But for now, let's just get names for all symbols if they exist in tokens table
            query_tokens = f"""
                SELECT symbol, name, coingecko_id 
                FROM tokens 
                WHERE symbol IN ({placeholders})
            """
            cur.execute(query_tokens, symbols)
            token_map = {row['symbol']: row for row in cur.fetchall()}
            
            # 3. Fetch Asset Metadata (if available in assets table, though it seemed empty)
            # We'll skip assets table since debug showed it was empty
            
            # Update signals
            total_market_return = 0
            count_market_return = 0
            advancers = 0
            decliners = 0
            
            for signal in signals:
                symbol = signal['symbol']
                
                # Set Name
                if symbol in token_map:
                    signal['name'] = token_map[symbol]['name']
                    signal['sector'] = 'Crypto'
                    signal['industry'] = 'Digital Assets'
                else:
                    # Default to symbol if no name found
                    signal['name'] = symbol
                    signal['sector'] = 'Equity' # Assumption for now
                    signal['industry'] = 'Unknown'
                
                # Set Price & Change
                if symbol in price_map and len(price_map[symbol]) > 0:
                    latest = price_map[symbol][0]
                    signal['price'] = float(latest['close'])
                    signal['volume_24h'] = float(latest['volume']) if latest['volume'] else 0
                    
                    # Calculate Change
                    if len(price_map[symbol]) >= 2:
                        prev = price_map[symbol][1]
                        if prev['close'] and prev['close'] > 0:
                            change = (latest['close'] - prev['close']) / prev['close']
                            signal['change_24h'] = float(change)
                            
                            # Market Stats Accumulation
                            total_market_return += change
                            count_market_return += 1
                            if change > 0:
                                advancers += 1
                            elif change < 0:
                                decliners += 1
                        else:
                            signal['change_24h'] = 0
                    else:
                        signal['change_24h'] = 0
                else:
                    # No price data found
                    signal['price'] = 0
                    signal['change_24h'] = 0
                    signal['volume_24h'] = 0
                
                # Market Cap - still tricky without shares outstanding
                # We'll leave it as 0 or estimate if we had shares
                signal['market_cap'] = 0

            # Update Market Summary
            if count_market_return > 0:
                avg_return = total_market_return / count_market_return
                market_sentiment = 'Bullish' if advancers > decliners else 'Bearish'
            else:
                avg_return = 0
                market_sentiment = 'Neutral'
                
            data['market_summary'] = {
                'avg_return': float(avg_return),
                'advancers': advancers,
                'decliners': decliners,
                'total_active': len(signals), # Using signals count as proxy for active scanned
                'market_sentiment': market_sentiment
            }
            
    except Exception as e:
        print(f"Error fetching data: {e}")
        import traceback
        traceback.print_exc()
        return
    finally:
        conn.close()
    
    # Save updated JSON
    with open(input_path, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"Successfully updated signals.json with legacy table data.")

if __name__ == "__main__":
    update_signals_json()
