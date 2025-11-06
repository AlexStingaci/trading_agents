import sqlite3
import pandas as pd
import requests
import os

def get_nasdaq_list():
    url = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
    response = requests.get(url)
    lines = response.text.splitlines()

    data = [line.split("|") for line in lines[1:-1]]  # Skippa header e footer
    df = pd.DataFrame(data, columns=lines[0].split("|"))
    return df[["Symbol", "Security Name"]]

def populate_titolo_table(conn, df):
    cursor = conn.cursor()
    count = 0
    for _, row in df.iterrows():
        acronimo = row["Symbol"]
        nome = row["Security Name"]
        try:
            cursor.execute(
                "INSERT INTO titolo (acronimo, nome) VALUES (?, ?)",
                (acronimo, nome)
            )
            count += 1
        except Exception as e:
            print(f"Errore su {acronimo}: {e}")
    conn.commit()
    print(f"✓ {count} titoli inseriti nella tabella 'titolo'")

if __name__ == "__main__":
    db_path = "trading.db"
    print("Scarico titoli NASDAQ...")
    df = get_nasdaq_list()

    conn = sqlite3.connect(db_path)
    populate_titolo_table(conn, df)
    conn.close()
