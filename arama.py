import os
os.environ["HF_HUB_OFFLINE"] = "1"   # load the model from local cache, no internet

import re
from pathlib import Path
import chromadb                       # vector database (stores and searches embeddings)
from sentence_transformers import SentenceTransformer, util

MODEL_ADI = "paraphrase-multilingual-MiniLM-L12-v2"

model = SentenceTransformer(MODEL_ADI)
PROJE_KLASORU = Path(__file__).parent                              # folder this file lives in
db = chromadb.PersistentClient(path=str(PROJE_KLASORU / "db"))     # works no matter where you run it from
koleksiyon = db.get_collection("notlar")                           # run indeksle.py first

# Stop words: appear everywhere, carry no meaning for search
GEREKSIZ = {"ve", "ile", "için", "bir", "bu", "şu", "ne", "diye", "mi", "mı",
            "da", "de", "gibi", "nasıl", "neden", "olan"}

# Finds the k chunks closest in meaning to the question
def semantic_ara(soru, k=3, ders=None):
    soru_vektoru = model.encode(soru, normalize_embeddings=True).tolist()
    filtre = {"ders": ders} if ders else None                      # filter by course only if one is given
    sonuc = koleksiyon.query(query_embeddings=[soru_vektoru], n_results=k, where=filtre)

    bulunanlar = []
    # Results come as lists inside a list (one per query), so take [0]
    for metin, bilgi, mesafe in zip(sonuc["documents"][0], sonuc["metadatas"][0], sonuc["distances"][0]):
        # Chroma returns squared L2 distance; for normalized vectors, cosine = 1 - distance/2
        benzerlik = 1 - mesafe / 2
        bulunanlar.append({"metin": metin, "ders": bilgi["ders"], "dosya": bilgi["dosya"], "benzerlik": benzerlik})
    return bulunanlar

# Turns text into a set of rough word roots
def kokler(metin):
    metin = metin.replace("I", "ı").replace("İ", "i").lower()    # Turkish-safe lowercase (Python gets I/İ wrong)
    kelimeler = re.findall(r"\w+", metin)                          # drop punctuation, list the words
    # Crude stemming: first 5 letters ("tabloda", "tablolar" -> "tablo"); skip short and stop words
    return {k[:5] for k in kelimeler if len(k) >= 3 and k not in GEREKSIZ}

# Classic keyword search: scores chunks by shared roots
def kelime_ara(soru, k=3, ders=None):
    filtre = {"ders": ders} if ders else None
    hepsi = koleksiyon.get(include=["documents", "metadatas"], where=filtre)   # fetch all chunks (no ranking)
    soru_kokleri = kokler(soru)

    bulunanlar = []
    for metin, bilgi in zip(hepsi["documents"], hepsi["metadatas"]):
        ortak = soru_kokleri & kokler(metin)                       # set intersection = shared roots
        if ortak:
            bulunanlar.append({"metin": metin, "ders": bilgi["ders"], "dosya": bilgi["dosya"],
                               "puan": len(ortak), "ortak": sorted(ortak)})

    bulunanlar.sort(key=lambda s: s["puan"], reverse=True)         # most shared roots first
    return bulunanlar[:k]

# Lists courses that have notes
def dersleri_listele():
    hepsi = koleksiyon.get(include=["metadatas"])
    return sorted({bilgi["ders"] for bilgi in hepsi["metadatas"]})  # set removes duplicates, sorted = A-Z

# Two-stage search: keyword search picks candidates, meaning ranks them
def iki_asamali_ara(soru, k=3, aday_sayisi=10, ders=None, esik=0.0):
    # Stage 1: pick candidate chunks by keywords
    adaylar = kelime_ara(soru, k=aday_sayisi, ders=ders)

    if not adaylar:
        # No keyword match -> fall back to semantic search
        sonuclar = semantic_ara(soru, k, ders=ders)
        aciklama = "kelime bulunamadı → semantic search kullanıldı"
    else:
        # Stage 2: re-rank candidates by meaning
        soru_vektoru = model.encode(soru, normalize_embeddings=True)
        aday_vektorleri = model.encode([a["metin"] for a in adaylar], normalize_embeddings=True)
        benzerlikler = util.cos_sim(soru_vektoru, aday_vektorleri)[0]

        for aday, benzerlik in zip(adaylar, benzerlikler):
            aday["benzerlik"] = float(benzerlik)                   # tensor -> plain number

        adaylar.sort(key=lambda a: a["benzerlik"], reverse=True)
        sonuclar = adaylar[:k]
        aciklama = f"{len(adaylar)} aday bulundu → anlamına göre sıralandı"

    # Drop results below the threshold (irrelevant)
    sonuclar = [s for s in sonuclar if s["benzerlik"] >= esik]
    return sonuclar, aciklama


if __name__ == "__main__":   # runs only with "python arama.py", not when imported
    soru = input("Sorunu yaz: ")

    print("\n SEMANTIC SEARCH")
    for s in semantic_ara(soru):
        print(f"  {s['benzerlik']:.3f}  [{s['ders']}/{s['dosya']}]  {s['metin'][:70]}...")

    print("\n KELİME ARAMASI")
    sonuclar = kelime_ara(soru)
    if not sonuclar:
        print("  Hiçbir sonuç bulunamadı.")
    for s in sonuclar:
        print(f"  {s['puan']} ortak kök {s['ortak']}  [{s['ders']}/{s['dosya']}]  {s['metin'][:70]}...")

    sonuclar, aciklama = iki_asamali_ara(soru)
    print(f"\n🔤➜🧠 İKİ AŞAMALI ARAMA ({aciklama})")
    for s in sonuclar:
        print(f"  {s['benzerlik']:.3f}  [{s['ders']}/{s['dosya']}]  {s['metin'][:70]}...")