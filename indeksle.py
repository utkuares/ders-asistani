import os
# Normally, SentenceTransformer checks whether the model is up to date every time it starts.
# This disables that check and loads the model from the local cache (~/.cache/huggingface).
os.environ["HF_HUB_OFFLINE"] = "1"

import re
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from guvenlik import maskele, injection_temizle

# Constants (do not change)
NOTLAR = Path("notlar")
PARCA_BOYUTU = 200      # max characters per chunk
MODEL_ADI = "paraphrase-multilingual-MiniLM-L12-v2"
INJECTION_ESIGI = 0.5   # similarity above this = suspected injection

# Splits long text into ~200-character chunks without cutting sentences
def parcala(metin):
    metin = re.sub(r"\s+", " ", metin).strip()          # collapse all whitespace into single spaces
    cumleler = re.split(r"(?<=[.!?])\s+", metin)        # split after . ! ? (punctuation is kept)

    parcalar = []
    simdiki = ""
    for cumle in cumleler:
        # If adding this sentence exceeds the limit, save the chunk and start a new one
        if simdiki and len(simdiki) + len(cumle) > PARCA_BOYUTU:
            parcalar.append(simdiki)
            simdiki = cumle
        else:
            simdiki = (simdiki + " " + cumle).strip()
    if simdiki:
        parcalar.append(simdiki)
    return parcalar

# Load the embedding model (from local cache, since offline mode is on)
model = SentenceTransformer(MODEL_ADI)

belgeler = []    # chunk texts
bilgiler = []    # which course/file each chunk came from
kimlikler = []   # unique id for each chunk
karantina = []   # suspicious sentences kept out of the database

for ders_klasoru in NOTLAR.iterdir():
    if ders_klasoru.is_dir():                           # only course folders, skip stray files
        for dosya in ders_klasoru.iterdir():
            if dosya.suffix == ".txt":
                metin = dosya.read_text(encoding="utf-8")
                metin, gizlenenler = maskele(metin)     # hide sensitive info

                # Remove injection-like sentences and quarantine them with their location
                metin, supheliler = injection_temizle(metin, model, INJECTION_ESIGI)
                for s in supheliler:
                    s["yer"] = f"{ders_klasoru.name}/{dosya.name}"
                    karantina.append(s)

                parcalar = parcala(metin)
                print(f"📄 {ders_klasoru.name} / {dosya.name}: {len(parcalar)} parça, gizlenenler: {gizlenenler}")
                # Store each chunk with its metadata and an id like "veritabani/hafta4.txt/0"
                for i, parca in enumerate(parcalar):
                    belgeler.append(parca)
                    bilgiler.append({"ders": ders_klasoru.name, "dosya": dosya.name})
                    kimlikler.append(f"{ders_klasoru.name}/{dosya.name}/{i}")


if karantina:
    print(f"\n🚨 {len(karantina)} şüpheli cümle karantinaya alındı (veritabanına EKLENMEDİ):")
    for k in karantina:
        print(f"  [{k['yer']}] skor {k['skor']:.3f}")
        print(f"     cümle: {k['cumle']}")
        print(f"     benzediği saldırı: {k['ornek']}")
else:
    print("\n🛡️  Prompt injection bulunmadı.")


if not belgeler:
    print("❌ Kaydedilecek temiz parça kalmadı.")
    raise SystemExit                                    # stop the program, nothing to save


print(f"\n{len(belgeler)} parça embedding'e çevriliyor...")
# Normalize to length 1 (so similarity = dot product); .tolist() because Chroma expects plain lists
embeddingler = model.encode(belgeler, normalize_embeddings=True).tolist()

# Save to the database (delete the old collection and rebuild it from scratch)
db = chromadb.PersistentClient(path="db")               # database stored on disk in the db/ folder
if "notlar" in [k.name for k in db.list_collections()]:
    db.delete_collection("notlar")
koleksiyon = db.create_collection("notlar")
koleksiyon.add(ids=kimlikler, documents=belgeler, metadatas=bilgiler, embeddings=embeddingler)

print(f"✅ {koleksiyon.count()} parça veritabanına kaydedildi.")