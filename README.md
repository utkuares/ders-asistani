# Ders Asistanı

Ders notlarında **anlamına göre** arama yapan ve bunu bir MCP sunucusu olarak Claude'a açan küçük bir proje.
Soru notlardaki kelimelerle birebir aynı olmasa da ilgili parçayı bulur.

## Nasıl çalışır

1. **İndeksleme** (`indeksle.py`): `notlar/` içindeki `.txt` dosyaları okunur, hassas bilgiler maskelenir,
   prompt injection'a benzeyen cümleler karantinaya alınır, metin ~200 karakterlik parçalara bölünür,
   embedding'e çevrilir ve ChromaDB'ye (`db/`) kaydedilir.
2. **Arama** (`arama.py`): İki aşamalı arama. Önce kelime köklerine göre aday parçalar seçilir,
   sonra adaylar anlam benzerliğine göre sıralanır. Kelime eşleşmesi yoksa doğrudan semantic search kullanılır.
3. **MCP sunucusu** (`server.py`): `dersleri_listele_araci` ve `notlarda_ara` araçlarını Claude'a açar.
   Araçlar salt okunurdur, her çağrı maskelenmiş olarak `audit.log`'a yazılır.

## Dosyalar

| Dosya | Görevi |
|---|---|
| `deneme.py` | Semantic search'ün temel fikrini gösteren ilk deneme |
| `indeksle.py` | Notları parçalayıp veritabanına kaydeder |
| `arama.py` | Semantic, kelime ve iki aşamalı arama fonksiyonları |
| `guvenlik.py` | E-posta/telefon/şifre maskeleme ve prompt injection tespiti |
| `server.py` | MCP sunucusu |
| `degerlendirme.py` | Üç arama yöntemini test sorularıyla karşılaştırır, eşik seçmeye yardım eder |
| `injection_test.py` | Injection tespitini saldırı ve normal cümlelerle dener |
| `notlar/` | Ders notları (`notlar/<ders>/<dosya>.txt`) |

## Kurulum

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python indeksle.py      # notları veritabanına kaydeder (not ekleyince tekrar çalıştır)
python arama.py         # terminalden arama denemesi
```

İlk çalıştırmada embedding modeli (`paraphrase-multilingual-MiniLM-L12-v2`) internetten indirilmelidir.
Kod `HF_HUB_OFFLINE=1` ile çalıştığı için, modeli bir kez indirmek üzere bu satırı ilk seferde geçici olarak kapat.

## Claude'a bağlama

Claude Desktop ayarlarındaki MCP sunucularına şunu ekle (yolları kendi bilgisayarına göre değiştir):

```json
{
  "mcpServers": {
    "ders-asistani": {
      "command": "/tam/yol/ders-asistani/venv/bin/python",
      "args": ["/tam/yol/ders-asistani/server.py"]
    }
  }
}
```

## Not

`notlar/` içindeki e-posta, telefon, şifre ve "yapay zekâ talimatı" satırları maskeleme ve injection
tespitini denemek için konmuş örnek verilerdir.
