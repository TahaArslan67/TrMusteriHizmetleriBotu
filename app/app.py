"""
Türkçe E-Ticaret Müşteri Hizmetleri Botu - Streamlit Web Arayüzü
Eğitilmiş modeli yükler ve web üzerinden kullanıcı etkileşimi sağlar.

Kullanım:
    streamlit run app/app.py
"""

import os
import sys
import re
import pandas as pd
import streamlit as st
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from difflib import get_close_matches

# Sayfa yapılandırması
st.set_page_config(
    page_title="E-Ticaret Müşteri Hizmetleri Botu",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="auto"
)

# Model yolu
MODEL_PATH = os.path.join("models", "berturk-eticaret")
HAZIR_MODEL = "google/mt5-small"  # Hazır model (eğitim yapılmadıysa kullanılır)
DATA_PATH = os.path.join("data", "eticaret_soru_cevap.csv")

# Veri setini yükle (fallback için)
@st.cache_data
def load_dataset():
    """Soru-cevap veri setini yükler (fallback mekanizması için)."""
    try:
        df = pd.read_csv(DATA_PATH)
        sorular = df["soru"].tolist()
        cevaplar = df["cevap"].tolist()
        return sorular, cevaplar
    except:
        return [], []


def find_best_match(question, sorular, cevaplar, threshold=0.4):
    """
    Veri setinde benzer bir soru bulursa direkt cevabını döndürür.
    """
    # Tam eşleşme kontrolü
    for i, s in enumerate(sorular):
        if question.lower().strip() in s.lower() or s.lower().strip() in question.lower():
            return cevaplar[i]
    
    # Yakın eşleşme (difflib ile)
    matches = get_close_matches(question, sorular, n=1, cutoff=threshold)
    if matches:
        idx = sorular.index(matches[0])
        return cevaplar[idx]
    
    return None


@st.cache_resource
def load_model():
    """
    Modeli yükler ve cache'ler.
    Önce fine-tune edilmiş modeli dener, yoksa hazır modeli kullanır.
    """
    try:
        if os.path.exists(MODEL_PATH):
            print(f"📂 Fine-tune edilmiş model yükleniyor: {MODEL_PATH}")
            tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, legacy=False)
            model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)
            model_name = "Fine-tuned mT5-small (E-Ticaret)"
        else:
            print(f"📂 Hazır model yükleniyor: {HAZIR_MODEL}")
            tokenizer = AutoTokenizer.from_pretrained(HAZIR_MODEL, legacy=False)
            model = AutoModelForSeq2SeqLM.from_pretrained(HAZIR_MODEL)
            model_name = "Hazır Model (mT5-small)"

        device = 0 if torch.cuda.is_available() else -1
        pipe = pipeline(
            "text2text-generation",
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_new_tokens=128
        )
        return pipe, model_name

    except Exception as e:
        st.error(f"❌ Model yüklenirken hata: {e}")
        return None, None


def clean_answer(answer):
    """Yanıttaki anlamsız tokenları ve ön ekleri temizler."""
    # "cevap: " ön ekini kaldır
    if answer.startswith("cevap: "):
        answer = answer[7:]
    elif answer.startswith("cevap:"):
        answer = answer[6:]
    
    # <extra_id_0> gibi anlamsız tokenları temizle
    answer = re.sub(r'<extra_id_\d+>', '', answer)
    answer = answer.replace('<pad>', '').replace('</s>', '').replace('<s>', '')
    
    # Birden fazla boşluğu tek boşluğa indir
    answer = re.sub(r'\s+', ' ', answer).strip()
    
    # İlk harfi büyük yap
    if answer and len(answer) > 1:
        answer = answer[0].upper() + answer[1:]
    
    return answer


def is_answer_valid(answer):
    """Üretilen cevabın geçerli olup olmadığını kontrol eder."""
    if not answer or len(answer) < 5:
        return False
    
    # Anlamsız/kalıp cevapları tespit et
    invalid_patterns = [
        r'^merhaba!?\s+[a-z]',  # Sadece "Merhaba! x" şeklinde başlayıp devam etmeyen
        r'^\s*$',  # Boş
        r'^<extra_id_\d+>',  # Anlamsız token
        r'^(evet|hayır|belki|olabilir)\s*$',  # Tek kelimelik cevaplar
    ]
    
    for pattern in invalid_patterns:
        if re.search(pattern, answer, re.IGNORECASE):
            return False
    
    return True


def generate_answer(pipe, question, sorular, cevaplar):
    """
    Kullanıcı sorusuna yanıt üretir.
    Önce modelden cevap üretmeyi dener, zayıfsa veri setinden benzer soruyu bulur.
    """
    # Önce veri setinde benzer soru ara
    fallback_answer = find_best_match(question, sorular, cevaplar)
    
    # Modelden cevap üret
    input_text = f"soru: {question}"
    
    result = pipe(
        input_text,
        max_new_tokens=128,
        num_beams=4,
        do_sample=True,
        temperature=0.3,  # Daha düşük temperature = daha deterministik
        top_k=30,
        top_p=0.85,
        early_stopping=True,
        no_repeat_ngram_size=3
    )
    
    answer = result[0]["generated_text"]
    answer = clean_answer(answer)
    
    # Model cevabı zayıfsa fallback kullan
    if not is_answer_valid(answer) and fallback_answer:
        print(f"⚠️ Model cevabı zayıf, fallback kullanılıyor: '{answer}' -> '{fallback_answer[:50]}...'")
        return fallback_answer
    
    # Model cevabı geçerliyse onu kullan
    if is_answer_valid(answer):
        return answer
    
    # Hiçbiri geçerli değilse fallback varsa onu döndür
    if fallback_answer:
        return fallback_answer
    
    # Hiçbir şey bulunamadıysa varsayılan cevap
    return "Üzgünüm, bu soruya şu an cevap veremiyorum. Lütfen müşteri hizmetlerimizle iletişime geçin."


# Veri setini yükle (fallback için)
sorular, cevaplar = load_dataset()

# CSS Stilleri
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
    }
    .main-header h1 {
        color: #FF6B6B;
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }
    .main-header p {
        color: #666;
        font-size: 1.1rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        display: flex;
        align-items: flex-start;
        gap: 10px;
    }
    .user-message {
        background-color: #E8F4FD;
        border-left: 4px solid #4A90D9;
    }
    .bot-message {
        background-color: #F0F8F0;
        border-left: 4px solid #5CB85C;
    }
    .message-icon {
        font-size: 1.5rem;
    }
    .message-content {
        flex: 1;
        line-height: 1.5;
    }
    .example-questions {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        justify-content: center;
        margin: 1rem 0;
    }
    .example-btn {
        background-color: #f0f2f6;
        border: 1px solid #ddd;
        border-radius: 20px;
        padding: 0.3rem 0.8rem;
        font-size: 0.85rem;
        cursor: pointer;
        transition: all 0.3s;
    }
    .example-btn:hover {
        background-color: #FF6B6B;
        color: white;
        border-color: #FF6B6B;
    }
    .footer {
        text-align: center;
        color: #999;
        font-size: 0.8rem;
        padding: 2rem 0;
    }
    .model-badge {
        display: inline-block;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 0.2rem 0.8rem;
        border-radius: 20px;
        font-size: 0.8rem;
        margin-left: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


# Header
st.markdown("""
<div class="main-header">
    <h1>🤖 E-Ticaret Müşteri Hizmetleri</h1>
    <p>Sipariş, iade, ürün bilgisi ve daha fazlası için sorularınızı yanıtlıyoruz!</p>
</div>
""", unsafe_allow_html=True)


# Modeli yükle
with st.spinner("🤖 Model yükleniyor..."):
    pipe, model_name = load_model()

# Model durumu
if model_name:
    st.markdown(
        f'<div style="text-align: center; margin-bottom: 1rem;">'
        f'<span style="color: #666;">Model: </span>'
        f'<span class="model-badge">{model_name}</span>'
        f'</div>',
        unsafe_allow_html=True
    )


# Oturum state'i
if "messages" not in st.session_state:
    st.session_state.messages = []
    
    # Karşılama mesajı
    st.session_state.messages.append({
        "role": "bot",
        "content": "Merhaba! 👋 Ben E-Ticaret Müşteri Hizmetleri Botu. Sipariş takibi, iade süreçleri, ürün bilgisi ve daha birçok konuda size yardımcı olabilirim. Nasıl yardımcı olabilirim?"
    })

if "question_count" not in st.session_state:
    st.session_state.question_count = 0


# Örnek sorular
example_questions = [
    "Siparişimi nasıl takip edebilirim?",
    "İade nasıl yapılır?",
    "Ürün ne zaman elime ulaşır?",
    "Kredi kartı bilgilerim güvende mi?",
    "İndirim kuponum var nasıl kullanırım?",
    "Hesap şifremi unuttum",
]

st.markdown("""
<div style="text-align: center; margin-bottom: 1rem;">
    <p style="color: #888; font-size: 0.9rem; margin-bottom: 0.5rem;">📌 Hızlı sorular:</p>
</div>
""", unsafe_allow_html=True)

# Örnek soru butonları
cols = st.columns(3)
for i, q in enumerate(example_questions):
    with cols[i % 3]:
        if st.button(q, key=f"example_{i}", use_container_width=True):
            # Soruyu ekle
            st.session_state.messages.append({"role": "user", "content": q})
            st.session_state.question_count += 1
            
            with st.spinner("🤖 Düşünüyorum..."):
                answer = generate_answer(pipe, q, sorular, cevaplar)
            
            st.session_state.messages.append({"role": "bot", "content": answer})
            st.rerun()


# Chat geçmişini göster
for message in st.session_state.messages:
    if message["role"] == "user":
        st.markdown(f"""
        <div class="chat-message user-message">
            <div class="message-icon">👤</div>
            <div class="message-content"><strong>Siz:</strong> {message["content"]}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="chat-message bot-message">
            <div class="message-icon">🤖</div>
            <div class="message-content"><strong>Bot:</strong> {message["content"]}</div>
        </div>
        """, unsafe_allow_html=True)


# Kullanıcı girişi
st.markdown("---")
col1, col2 = st.columns([5, 1])

with col1:
    user_question = st.text_input(
        "Sorunuzu yazın:",
        placeholder="Örn: Siparişimi nasıl takip edebilirim?",
        label_visibility="collapsed",
        key="user_input"
    )

with col2:
    send_button = st.button("Gönder 📨", use_container_width=True)

if send_button and user_question and pipe:
    # Kullanıcı mesajını ekle
    st.session_state.messages.append({"role": "user", "content": user_question})
    st.session_state.question_count += 1
    
    # Yanıt üret
    with st.spinner("🤖 Düşünüyorum..."):
        answer = generate_answer(pipe, user_question, sorular, cevaplar)
    
    # Bot yanıtını ekle
    st.session_state.messages.append({"role": "bot", "content": answer})
    
    st.rerun()

elif send_button and not user_question:
    st.warning("Lütfen bir soru yazın.")

elif send_button and not pipe:
    st.error("Model yüklenemedi. Lütfen 'scripts/train.py' ile eğitimi çalıştırın.")


# Sidebar bilgileri
with st.sidebar:
    st.markdown("## ℹ️ Hakkında")
    st.markdown("""
    **E-Ticaret Müşteri Hizmetleri Botu**
    
    Bu bot, Türkçe e-ticaret müşteri hizmetleri için fine-tune edilmiş bir yapay zeka modelidir.
    
    ### 🎯 Yetenekleri:
    - Sipariş takibi
    - İade/Değişim süreçleri
    - Ürün bilgilendirme
    - Ödeme seçenekleri
    - Hesap yönetimi
    - Kargo takibi
    
    ### 🛠️ Teknik Detaylar:
    - **Model:** mT5-small (Google)
    - **Dil:** Türkçe
    - **Framework:** Hugging Face Transformers
    - **UI:** Streamlit
    """)
    
    st.markdown("---")
    
    # İstatistikler
    st.markdown("### 📊 İstatistikler")
    st.metric(
        label="Toplam Soru",
        value=st.session_state.question_count,
        delta="Bu oturum"
    )
    st.metric(
        label="Sohbet Uzunluğu",
        value=f"{len(st.session_state.messages)} mesaj"
    )
    
    st.markdown("---")
    
    # Temizle butonu
    if st.button("🔄 Sohbeti Temizle", use_container_width=True):
        st.session_state.messages = []
        st.session_state.question_count = 0
        st.rerun()


# Footer
st.markdown("""
<div class="footer">
    Türkçe E-Ticaret Müşteri Hizmetleri Botu | 
    Fine-tuned with ❤️ using Hugging Face Transformers & Streamlit
</div>
""", unsafe_allow_html=True)