import os
os.environ["HF_HUB_OFFLINE"] = "1"   # load the model from local cache, no internet

from arama import semantic_ara, kelime_ara, iki_asamali_ara

# Test set: (question, a phrase found in the correct chunk)
# None -> the notes have no answer to this question
TEST = [
    ("Tablolarda aynı bilgi tekrar etmesin diye ne yapılır?", "Normalizasyon"),
    ("What is database normalization?", "Normalizasyon"),
    ("Her satırı benzersiz şekilde tanımlayan sütuna ne denir?", "Birincil anahtar"),
    ("Bir hücrede birden fazla değer olabilir mi?", "Birinci normal form"),
    ("Büyük listeleri hızlıca sıralamak için hangi yöntem kullanılır?", "Hızlı sıralama"),
    ("Yavaş ama anlaşılması kolay sıralama algoritması hangisi?", "Kabarcık"),
    ("quicksort ortalama karmaşıklığı nedir", "Hızlı sıralama"),
    ("How can I contact the teacher?", "Sorularınız"),
    ("İki tabloyu nasıl birleştiririm?", "JOIN"),
    ("Tablodan veri okumak için hangi komut kullanılır?", "SELECT"),
    ("Sorgu sonuçlarını bir koşula göre nasıl filtrelerim?", "WHERE"),
    ("Notlarıma göre fotosentez nedir?", None),
    ("Türkiye'nin başkenti neresi?", None),
    ("Python'da liste nasıl oluşturulur?", None),
]

def dogru_mu(sonuc, beklenen):
    """Does the expected phrase appear in the result text?"""
    return beklenen.lower() in sonuc["metin"].lower()

# Same interface for all three methods: question in, result list out
# [0]: iki_asamali_ara returns (results, explanation); keep only results
YONTEMLER = {
    "Semantic":     lambda soru: semantic_ara(soru, k=3),
    "Kelime":       lambda soru: kelime_ara(soru, k=3),
    "Iki asamali":  lambda soru: iki_asamali_ara(soru, k=3)[0],
}

cevapli = [(soru, beklenen) for soru, beklenen in TEST if beklenen]   
cevapsiz = [soru for soru, beklenen in TEST if not beklenen]       

print("\n📋 SORU SORU (✓ = doğru parça ilk sırada)\n")
print(f"{'Soru':<55} {'Sem':>4} {'Kel':>4} {'İki':>4}")   # <55 / >4: left/right align in fixed-width columns
for soru, beklenen in cevapli:
    isaretler = []
    for ara in YONTEMLER.values():
        sonuclar = ara(soru)
        # ✓ only if there is a result AND the first one is correct
        isaretler.append("✓" if sonuclar and dogru_mu(sonuclar[0], beklenen) else "✗")
    print(f"{soru[:55]:<55} {isaretler[0]:>4} {isaretler[1]:>4} {isaretler[2]:>4}")


print(f"\n📊 YÖNTEMLER ({len(cevapli)} cevaplı soru)\n")
print(f"{'Yöntem':<14} {'İlk sırada doğru':>18} {'İlk 3te doğru':>15}")
for ad, ara in YONTEMLER.items():
    ilk = ilk3 = 0
    for soru, beklenen in cevapli:
        sonuclar = ara(soru)
        if sonuclar and dogru_mu(sonuclar[0], beklenen):    # correct at rank 1
            ilk += 1
        if any(dogru_mu(s, beklenen) for s in sonuclar):    # correct anywhere in top 3
            ilk3 += 1
    print(f"{ad:<14} {ilk:>14}/{len(cevapli)} {ilk3:>11}/{len(cevapli)}")


# Scores of correct top results for answerable questions
dogru_skorlar = []
for soru, beklenen in cevapli:
    sonuclar, _ = iki_asamali_ara(soru, k=3)    # _: ignore the explanation
    if sonuclar and dogru_mu(sonuclar[0], beklenen):
        dogru_skorlar.append(sonuclar[0]["benzerlik"])

# Scores of the best (but irrelevant) result for unanswerable questions
alakasiz_skorlar = []
for soru in cevapsiz:
    sonuclar, _ = iki_asamali_ara(soru, k=3)
    alakasiz_skorlar.append(sonuclar[0]["benzerlik"] if sonuclar else -1)   # -1 = nothing returned

print("\n🎚️  BENZERLİK EŞİĞİ (iki aşamalı arama)\n")
print("Doğru cevapların skorları  :", " ".join(f"{s:.3f}" for s in sorted(dogru_skorlar)))
print("Alakasız sonuçların skorları:", " ".join(f"{s:.3f}" for s in sorted(alakasiz_skorlar)))
print(f"\n{'Eşik':>6} {'Doğru cevap korunur':>22} {'Alakasız reddedilir':>22}")
# Try each threshold: a good one keeps all correct answers and rejects all irrelevant ones
for esik in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
    korunan = sum(s >= esik for s in dogru_skorlar)         # True counts as 1
    reddedilen = sum(s < esik for s in alakasiz_skorlar)
    print(f"{esik:>6.2f} {korunan:>18}/{len(dogru_skorlar)} {reddedilen:>18}/{len(alakasiz_skorlar)}")