import pandas as pd
import os

def unisci_csv(cartella_input, file_output):
    tutti_dati = []

    for file in os.listdir(cartella_input):
        if file.endswith(".csv"):
            path = os.path.join(cartella_input, file)
            try:
                df = pd.read_csv(path)

                # Verifica che abbia le colonne attese
                if set(['Titolo', 'data', 'open', 'high', 'low', 'close', 'volume']).issubset(df.columns):
                    df.rename(columns={'open': 'openR'}, inplace=True)
                    tutti_dati.append(df)
                else:
                    print(f"✗ Colonne mancanti in {file}, saltato.")
            except Exception as e:
                print(f"Errore con {file}: {e}")

    if tutti_dati:
        df_finale = pd.concat(tutti_dati, ignore_index=True)

        # ✅ Salva con UTF-8 BOM per compatibilità Google Sheets
        df_finale.to_csv(file_output, index=False, encoding='utf-8-sig')
        print(f"✓ File unificato salvato come: {file_output}")
    else:
        print("⚠️ Nessun file valido da unire.")

if __name__ == "__main__":
    cartella_input = "single_stocks/nasdaq_data"
    file_output = "allStocks.csv"
    unisci_csv(cartella_input, file_output)
