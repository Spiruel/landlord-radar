# storage.py
import duckdb
import json

def init_db(db_path):
    # DuckDB operates on the file directly
    conn = duckdb.connect(db_path)
    conn.execute('''
        CREATE TABLE IF NOT EXISTS properties (
            url VARCHAR PRIMARY KEY,
            title VARCHAR,
            price VARCHAR,
            location VARCHAR,
            bedrooms INTEGER,
            bathrooms INTEGER,
            property_type VARCHAR,
            description VARCHAR,
            features VARCHAR,
            date_available VARCHAR,
            is_hmo BOOLEAN,
            landlord_id VARCHAR,
            landlord_name VARCHAR,
            lat DOUBLE,
            lng DOUBLE,
            epc_rating VARCHAR,
            last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    # Additive migration for a database created before these columns existed -
    # CREATE TABLE IF NOT EXISTS above is a no-op against an already-created
    # table, so an existing hmo_properties.db needs these added explicitly.
    conn.execute('ALTER TABLE properties ADD COLUMN IF NOT EXISTS landlord_id VARCHAR')
    conn.execute('ALTER TABLE properties ADD COLUMN IF NOT EXISTS landlord_name VARCHAR')
    conn.execute('ALTER TABLE properties ADD COLUMN IF NOT EXISTS lat DOUBLE')
    conn.execute('ALTER TABLE properties ADD COLUMN IF NOT EXISTS lng DOUBLE')
    conn.execute('ALTER TABLE properties ADD COLUMN IF NOT EXISTS epc_rating VARCHAR')
    return conn

def save_property(db_path, data):
    import datetime
    # Convert features list to JSON string for storage
    features_json = json.dumps(data.get("features", []))
    now = datetime.datetime.now()

    with duckdb.connect(db_path) as conn:
        conn.execute('''
            INSERT INTO properties (
                url, title, price, location, bedrooms, bathrooms,
                property_type, description, features, date_available, is_hmo,
                landlord_id, landlord_name, lat, lng, epc_rating, last_seen
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (url) DO UPDATE SET
                title=excluded.title,
                price=excluded.price,
                location=excluded.location,
                bedrooms=excluded.bedrooms,
                bathrooms=excluded.bathrooms,
                property_type=excluded.property_type,
                description=excluded.description,
                features=excluded.features,
                date_available=excluded.date_available,
                is_hmo=excluded.is_hmo,
                landlord_id=excluded.landlord_id,
                landlord_name=excluded.landlord_name,
                lat=excluded.lat,
                lng=excluded.lng,
                epc_rating=excluded.epc_rating,
                last_seen=?
        ''', (
            data.get("url"), data.get("title"), data.get("price"), data.get("location"),
            data.get("bedrooms"), data.get("bathrooms"), data.get("property_type"),
            data.get("description"), features_json, data.get("date_available"),
            data.get("is_hmo"), data.get("landlord_id"), data.get("landlord_name"),
            data.get("lat"), data.get("lng"), data.get("epc_rating"), now, now
        ))

def load_all_properties(db_path):
    conn = duckdb.connect(db_path)
    # Return as a list of dicts for backward compatibility
    return conn.execute("SELECT * FROM properties").fetchdf().to_dict('records')
