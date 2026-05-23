# 🤖 Türkçe E-Ticaret Müşteri Hizmetleri Botu

<div align="center">
  <p>
    <strong>Fine-tuned Türkçe Müşteri Hizmetleri Asistanı</strong><br>
    Google mT5-small modeli ile e-ticaret alanında fine-tuning yapılmış yapay zeka botu.
  </p>
  
  <p>
    <img src="https://img.shields.io/badge/Python-3.9+-blue?logo=python" alt="Python">
    <img src="https://img.shields.io/badge/Framework-Hugging%20Face%20Transformers-yellow?logo=huggingface" alt="HuggingFace">
    <img src="https://img.shields.io/badge/UI-Streamlit-red?logo=streamlit" alt="Streamlit">
    <img src="https://img.shields.io/badge/Model-mT5--small-green" alt="mT5">
    <img src="https://img.shields.io/badge/Dil-T%C3%BCrk%C3%A7e-orange" alt="Turkish">
  </p>
</div>

---

## 📋 Proje Hakkında

Bu proje, **Google mT5-small** modelinin **e-ticaret sektörüne özel** olarak fine-tune edilmesiyle oluşturulmuş bir **Türkçe Müşteri Hizmetleri Botu'dur.**

**Neden E-Ticaret?**
- Günümüzün en hızlı büyüyen sektörü
- Müşteri hizmetleri talebinin en yoğun olduğu alan
- Gerçek dünya problemlerine çözüm üreten, CV'de güçlü duran bir proje

## 🎯 Yetenekler

| Kategori | Açıklama |
|----------|----------|
| 📦 **Sipariş Takibi** | Sipariş durumu, kargo takibi, teslimat süreçleri |
| 🔄 **İade & Değişim** | İade süreci, değişim politikası, kargo iadesi |
| 💳 **Ödeme İşlemleri** | Kredi kartı, taksit, havale, kapıda ödeme |
| 👤 **Hesap Yönetimi** | Şifre sıfırlama, üyelik, adres değişikliği |
| 🛒 **Ürün Bilgisi** | Stok durumu, beden seçimi, ürün özellikleri |
| 🚚 **Kargo Bilgisi** | Kargo firmaları, teslimat süresi, yurtdışı gönderim |
| 🏷️ **Kampanyalar** | İndirim kuponu, puan kullanımı, özel gün kampanyaları |

## 🏗️ Proje Yapısı

```
TrMusteriHizmetleriBotu/
├── 📁 data/
│   └── eticaret_soru_cevap.csv     # 50+ Türkçe soru-cevap çifti
├── 📁 scripts/
│   ├── train.py                     # Fine-tuning scripti
│   └── inference.py                 # Çıkarım (inference) scripti
├── 📁 app/
│   └── app.py                       # Streamlit web arayüzü
├── 📁 models/                       # Eğitilmiş model (git-ignored)
├── requirements.txt                 # Python bağımlılıkları
└── README.md                        # Proje dokümantasyonu
```

## 🚀 Kurulum

### 1️⃣ Depoyu Klonla

```bash
git clone https://github.com/TahaArslan67/TrMusteriHizmetleriBotu.git
cd TrMusteriHizmetleriBotu
```

### 2️⃣ Bağımlılıkları Yükle

```bash
pip install -r requirements.txt
```

### 3️⃣ Modeli Eğit (Opsiyonel - Kendi verinizle fine-tune yapmak için)

```bash
python scripts/train.py
```

Bu işlem:
- Google mT5-small modelini indirir
- 50+ e-ticaret soru-cevap çifti ile fine-tune eder
- Eğitilmiş modeli `models/berturk-eticaret/` klasörüne kaydeder

**Not:** Eğitim GPU olmadan da çalışır, ancak GPU önerilir. CPU'da eğitim yaklaşık 5-10 dakika sürer.

### 4️⃣ Botu Çalıştır

#### 🖥️ Terminal üzerinden (Interaktif Sohbet):

```bash
python scripts/inference.py
```

#### 🌐 Web Arayüzü ile:

```bash
streamlit run app/app.py
```

## 💡 Kullanım Örnekleri

### Command Line (Tek Soru):
```bash
python scripts/inference.py --soru "Siparişimi nasıl takip edebilirim?"
```

### Streamlit Web Arayüzü:
```bash
streamlit run app/app.py
```

Tarayıcınızda `http://localhost:8501` adresinde açılır.

### Örnek Sorular:
```
❓ Siparişimi nasıl takip edebilirim?
❓ İade nasıl yapılır?
❓ Kredi kartı bilgilerim güvende mi?
❓ Ürün ne zaman elime ulaşır?
❓ İndirim kuponum var nasıl kullanırım?
❓ Hesap şifremi unuttum
```

## 🧠 Teknik Detaylar

### Model Mimarisi

- **Temel Model:** `google/mt5-small` (Multilingual T5)
- **Parametre:** ~300M
- **Fine-tuning Yöntemi:** Seq2Seq (Sequence-to-Sequence)
- **Eğitim Verisi:** 50+ Türkçe e-ticaret soru-cevap çifti
- **Tokenizasyon:** SentencePiece (mT5 tokenizer)
- **Maksimum Uzunluk:** 128 token

### Hiperparametreler

| Parametre | Değer |
|-----------|-------|
| Epoch | 10 |
| Batch Size | 4 |
| Learning Rate | 5e-5 (default) |
| Optimizer | AdamW |
| Warmup Steps | 100 |
| Beam Search | 4 beam |
| Temperature | 0.7 |
| Top-k | 50 |
| Top-p | 0.95 |

## 🛠️ Kullanılan Teknolojiler

- **[Hugging Face Transformers](https://huggingface.co/docs/transformers/index)** - Model eğitimi ve çıkarım
- **[Google mT5](https://huggingface.co/google/mt5-small)** - Çok dilli Transformer modeli
- **[Streamlit](https://streamlit.io/)** - Web arayüzü
- **[PyTorch](https://pytorch.org/)** - Derin öğrenme framework'ü
- **[Datasets](https://huggingface.co/docs/datasets/index)** - Veri seti yönetimi

## 📊 Performans

Fine-tuning sonrası model, e-ticaret alanında aşağıdaki konularda başarılı yanıtlar üretir:

- ✅ Sipariş takibi ve kargo sorgulama
- ✅ İade/değişim süreçleri
- ✅ Ödeme ve fatura işlemleri
- ✅ Hesap yönetimi
- ✅ Ürün bilgilendirme

## 🔮 Gelecek Geliştirmeler

- [ ] Daha büyük veri seti ile eğitim (500+ soru-cevap)
- [ ] Çoklu dil desteği (İngilizce, Almanca)
- [ ] Sesli asistan entegrasyonu
- [ ] WhatsApp/Telegram bot entegrasyonu
- [ ] Müşteri memnuniyeti skorlama
- [ ] Canlı müşteri temsilcisine yönlendirme

## 🤝 Katkıda Bulunma

1. Fork'layın
2. Feature branch oluşturun (`git checkout -b feature/yeni-ozellik`)
3. Değişikliklerinizi commit'leyin (`git commit -m 'Yeni özellik eklendi'`)
4. Branch'inizi push'layın (`git push origin feature/yeni-ozellik`)
5. Pull Request oluşturun

## 📝 Lisans

Bu proje **MIT lisansı** ile lisanslanmıştır.

## 👨‍💻 Geliştirici

**İletişim:** [GitHub Profiliniz]

---

<div align="center">
  <p>⭐ Bu projeyi beğendiyseniz yıldız vermeyi unutmayın!</p>
  <p><strong>Fine-tuned with ❤️ using Hugging Face Transformers</strong></p>
</div>