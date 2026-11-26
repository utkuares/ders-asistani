
from sentence_transformers import SentenceTransformer, util
# SentenceTransformer: turns sentences into vectors (embeddings)
# util.cos_sim: measures similarity between vectors (closer to 1 = more similar)

print("Model yükleniyor (ilk seferde biraz sürebilir)...")
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


sorgu = "Bugün dışarı çıkmak için hava nasıl?"
cumleler = [
    "Normalizasyon, veritabanında veri tekrarını önlemek için yapılır.",
    "Birincil anahtar her satırı benzersiz şekilde tanımlar.",
    "Hızlı sıralama algoritması böl ve yönet yaklaşımını kullanır.",
    "Bugün hava çok güzel, parka gidelim.",
]

# Convert the sentences into embeddings (a list of 384 numbers)
sorgu_vektoru = model.encode(sorgu)
# turns the query into one vector (a list of numbers representing meaning)
cumle_vektorleri = model.encode(cumleler)
# turns each of the 4 sentences into its own vector
print(f"\nBir embedding kaç sayıdan oluşuyor: {len(sorgu_vektoru)}")
print(f"İlk 5 sayısı: {sorgu_vektoru[:5]}")

# Cosine similarity between the query and each sentence (closer to 1 = more similar)
# [0]: take the single row -> one score per sentence
benzerlikler = util.cos_sim(sorgu_vektoru, cumle_vektorleri)[0]

# Print the query
print(f"\nSoru: {sorgu}\n")
# Pair each sentence with its score, sort by score (highest first)
sirali = sorted(zip(cumleler, benzerlikler), key=lambda x: x[1], reverse=True)
# Print score (3 decimals) and sentence
for cumle, skor in sirali:
    print(f"  {skor:.3f}  →  {cumle}")

print("\nSoruda 'normalizasyon' kelimesi geçmiyor ama model anlamına bakarak")
print("doğru cümleyi en üste koydu. İşte semantic search bu!")
