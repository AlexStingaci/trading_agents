import os
import sqlite3
import pandas as pd

def get_id_titolo(conn, acronimo):
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM titolo WHERE acronimo = ?", (acronimo,))
    result = cursor.fetchone()
    return result[0] if result else None

def insert_dati_from_csv(file_path, acronimo, conn):
    id_titolo = get_id_titolo(conn, acronimo)
    if id_titolo is None:
        print(f"✗ Ticker '{acronimo}' non trovato nella tabella 'titolo'.")
        return

    try:
        df = pd.read_csv(file_path)

        # Rinomina colonne per mappare al DB
        df.rename(columns={
            'data': 'dataD',
            'open': 'openR'
        }, inplace=True)

        cursor = conn.cursor()
        count = 0
        for _, row in df.iterrows():
            cursor.execute("""
                INSERT INTO dato (openR, low, high, dataD, volume, close, idTitolo)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                row['openR'],
                row['low'],
                row['high'],
                row['dataD'],
                row['volume'],
                row['close'],
                id_titolo
            ))
            count += 1

        conn.commit()
        print(f"✓ Inseriti {count} record per {acronimo}")

    except Exception as e:
        print(f"Errore con {file_path}: {e}")

def popola_tabella_dato_da_csv(folder_path, db_path):
    conn = sqlite3.connect(db_path)

    for file in os.listdir(folder_path):
        if file.endswith(".csv"):
            acronimo = os.path.splitext(file)[0]
            file_path = os.path.join(folder_path, file)
            insert_dati_from_csv(file_path, acronimo, conn)

    conn.close()

if __name__ == "__main__":
    db_path = "trading.db"
    folder_path = "single_stocks/nasdaq_data"  # Cartella con i CSV

    popola_tabella_dato_da_csv(folder_path, db_path)
