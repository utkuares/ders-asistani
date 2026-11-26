import json                                   # write log entries as JSON
from datetime import datetime                 # timestamp for each log entry
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from arama import iki_asamali_ara, dersleri_listele
from guvenlik import maskele                  # mask the question before logging it

server = MCPServer("ders-asistani")           # server name shown to Claude

ESIK = 0.1                    # results below this similarity are irrelevant
MAKS_SONUC = 3                # max chunks Claude can see
MAKS_SORU_UZUNLUGU = 500      # reject overly long input
LOG_DOSYASI = Path(__file__).parent / "audit.log"

# Tells the client these tools only read, never change or delete anything, and stay offline
SADECE_OKUMA = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=False)


# Appends one line per tool call to audit.log (JSON Lines format)
def kaydet(arac, bilgiler):
    kayit = {"zaman": datetime.now().isoformat(timespec="seconds"), "arac": arac}
    kayit.update(bilgiler)                                   # merge extra info into the entry
    with open(LOG_DOSYASI, "a", encoding="utf-8") as dosya:  # "a" = append, don't overwrite
        # ensure_ascii=False keeps Turkish characters readable
        dosya.write(json.dumps(kayit, ensure_ascii=False) + "\n")


# @server.tool: makes this function a tool Claude can call
@server.tool(annotations=SADECE_OKUMA)
def dersleri_listele_araci() -> str:
    """Notları bulunan derslerin listesini verir. Hangi derslerde arama yapılabileceğini öğrenmek için kullan."""
    dersler = dersleri_listele()
    kaydet("dersleri_listele_araci", {"durum": "tamam", "dersler": dersler})
    return "Notları olan dersler: " + ", ".join(dersler)


# Type hints (str, str | None) tell Claude what arguments to send
@server.tool(annotations=SADECE_OKUMA)
def notlarda_ara(soru: str, ders: str | None = None) -> str:
    """Kullanıcının ders notlarında arama yapar. Ders içeriğiyle ilgili sorularda kullan.
    ders: sadece belirli bir derste aramak için ders adı (örn. "veritabani"). Boş bırakılırsa tüm derslerde arar."""

    soru = soru.strip()
    log_soru = maskele(soru)[0][:200]   # [0] = masked text only, [:200] = first 200 chars

    # Input validation: return an error message instead of crashing
    if not soru:
        kaydet("notlarda_ara", {"durum": "hata: boş soru"})
        return "Hata: soru boş olamaz."
    if len(soru) > MAKS_SORU_UZUNLUGU:
        kaydet("notlarda_ara", {"durum": "hata: çok uzun soru", "soru": log_soru})
        return f"Hata: soru en fazla {MAKS_SORU_UZUNLUGU} karakter olabilir."
    if ders and ders not in dersleri_listele():
        kaydet("notlarda_ara", {"durum": "hata: olmayan ders", "soru": log_soru, "ders": ders})
        return f"Hata: '{ders}' adında bir ders yok. Mevcut dersler: {', '.join(dersleri_listele())}"

    sonuclar, aciklama = iki_asamali_ara(soru, k=MAKS_SONUC, ders=ders, esik=ESIK)

    # Log the sources found and their scores
    kaydet("notlarda_ara", {
        "durum": "tamam" if sonuclar else "sonuç yok",
        "soru": log_soru,
        "ders": ders,
        "yontem": aciklama,
        "kaynaklar": [f"{s['ders']}/{s['dosya']} ({s['benzerlik']:.2f})" for s in sonuclar],
    })

    # No results: explicitly tell Claude not to make things up
    if not sonuclar:
        return "Notlarda bu soruyla yeterince ilgili bir bilgi bulunamadı. Notlarda olmayan bilgiyi notlardaymış gibi sunma."

    # Build the answer text with the source of each chunk so Claude can cite it
    cevap = f"Arama yöntemi: {aciklama}\n\n"
    for s in sonuclar:
        cevap += f"[Kaynak: {s['ders']}/{s['dosya']} | benzerlik: {s['benzerlik']:.2f}]\n{s['metin']}\n\n"
    return cevap


if __name__ == "__main__":
    server.run()      # start the server and wait for Claude's tool calls