"""
Veri Artırma Scripti - Her soru-cevap çiftinden varyasyonlar üretir.
"""
import pandas as pd
import os
import re

DATA_PATH = os.path.join("data", "eticaret_soru_cevap.csv")
OUTPUT_PATH = os.path.join("data", "eticaret_soru_cevap_genisletilmis.csv")

# Soru varyasyonları için dönüşüm kalıpları
soru_kaliplari = {
    "nasıl": ["nasıl", "ne şekilde", "hangi yöntemle", "nasıl yapabilirim"],
    "nedir": ["nedir", "nelerdir", "hangileridir"],
    "nerede": ["nerede", "nereden", "nereye"],
    "ne zaman": ["ne zaman", "kaç günde", "ne kadar sürede", "kaç iş gününde"],
    "mı": ["mı", "mi", "mu", "mü"],
    "var mı": ["var mı", "mevcut mu", "bulunuyor mu", "sunuyor musunuz"],
}

def soru_varyasyonlari_uret(soru):
    """Bir sorudan farklı varyasyonlar üretir."""
    varyasyonlar = [soru]
    
    # Soru kelimesini değiştir
    if soru.startswith("Nasıl") or soru.startswith("nasıl"):
        for k in soru_kaliplari["nasıl"][1:]:
            yeni = k + soru[5:].capitalize() if soru[5:] else soru
            varyasyonlar.append(k + " " + soru[5:].strip() if len(soru) > 5 else soru)
    
    # "nasıl" geçiyorsa
    if "nasıl" in soru.lower():
        for k in soru_kaliplari["nasıl"][1:3]:
            varyasyonlar.append(soru.lower().replace("nasıl", k, 1).capitalize())
    
    # "nerede" geçiyorsa
    if "nerede" in soru.lower():
        for k in soru_kaliplari["nerede"][1:]:
            varyasyonlar.append(soru.lower().replace("nerede", k, 1).capitalize())
    
    # "ne zaman" geçiyorsa
    if "ne zaman" in soru.lower():
        for k in soru_kaliplari["ne zaman"][1:]:
            varyasyonlar.append(soru.lower().replace("ne zaman", k, 1).capitalize())
    
    # Soru ekle/çıkar
    if "?" not in soru:
        if "mı" in soru.lower() or "mi" in soru.lower() or "mu" in soru.lower() or "mü" in soru.lower():
            varyasyonlar.append(soru + "?")
    
    # Bazı soruları kısalt
    if len(soru) > 30:
        # Kısa versiyon
        kisalt = soru.replace("nasıl", "").replace("yapabilirim", "").replace("edebilirim", "").strip()
        if len(kisalt) > 10:
            varyasyonlar.append(kisalt.capitalize())
    
    # Merhaba vb selamlaşma ekle/çıkar
    selamlar = ["Merhaba, ", "Merhaba ", "Selam, ", ""]
    for selam in selamlar:
        if soru.startswith(tuple(s.replace(", ", "") for s in selamlar[:3])):
            sade_soru = re.sub(r'^(Merhaba[,\s]*|Selam[,\s]*)', '', soru).strip().capitalize()
            if sade_soru and sade_soru != soru:
                varyasyonlar.append(sade_soru)
    
    # Benzersiz yap
    return list(set(varyasyonlar))[:5]  # En fazla 5 varyasyon


def cevap_varyasyonlari_uret(cevap):
    """Cevabın farklı versiyonlarını üretir (hafif değişiklikler)."""
    varyasyonlar = [cevap]
    
    # Kısa cevap versiyonu (ilk 2 cümle)
    cumleler = cevap.split('.')
    if len(cumleler) > 2:
        kisa_cevap = '. '.join(cumleler[:2]) + '.'
        varyasyonlar.append(kisa_cevap)
    
    # Selamlama ekle/çıkar
    if cevap.startswith("Merhaba!"):
        varyasyonlar.append(cevap[9:].strip())
    elif not cevap.startswith("Merhaba"):
        varyasyonlar.append(f"Merhaba! {cevap[0].lower()}{cevap[1:]}")
    
    # Bazı ifadeleri değiştir
    if "edebilirsiniz" in cevap:
        varyasyonlar.append(cevap.replace("edebilirsiniz", "bilirsiniz"))
        varyasyonlar.append(cevap.replace("edebilirsiniz", "abilirsiniz"))
    
    return list(set(varyasyonlar))[:3]  # En fazla 3 varyasyon


def main():
    print("📂 Veri yükleniyor...")
    df = pd.read_csv(DATA_PATH)
    print(f"✅ Orijinal: {len(df)} örnek")
    
    genisletilmis_data = {"soru": [], "cevap": []}
    
    for _, row in df.iterrows():
        soru = str(row["soru"]).strip()
        cevap = str(row["cevap"]).strip()
        
        # Soru varyasyonları
        soru_varyasyonlari = soru_varyasyonlari_uret(soru)
        
        # Cevap varyasyonları
        cevap_varyasyonlari = cevap_varyasyonlari_uret(cevap)
        
        # Tüm kombinasyonları ekle
        for s_varyasyon in soru_varyasyonlari:
            for c_varyasyon in cevap_varyasyonlari:
                genisletilmis_data["soru"].append(s_varyasyon)
                genisletilmis_data["cevap"].append(c_varyasyon)
    
    df_genis = pd.DataFrame(genisletilmis_data)
    
    # Orijinal veriyi de ekle (eğer yoksa)
    orijinal_sorular = set(df["soru"].tolist())
    for _, row in df.iterrows():
        if row["soru"] not in df_genis["soru"].tolist():
            df_genis = pd.concat([df_genis, pd.DataFrame([{"soru": row["soru"], "cevap": row["cevap"]}])], ignore_index=True)
    
    print(f"✅ Genişletilmiş: {len(df_genis)} örnek")
    
    df_genis.to_csv(OUTPUT_PATH, index=False, quoting=1)
    print(f"💾 Kaydedildi: {OUTPUT_PATH}")
    
    # İstatistik
    print(f"\n📊 İstatistikler:")
    print(f"   - Benzersiz soru: {df_genis['soru'].nunique()}")
    print(f"   - Benzersiz cevap: {df_genis['cevap'].nunique()}")
    print(f"   - Toplam örnek: {len(df_genis)}")


if __name__ == "__main__":
    main()