"""
Türkçe E-Ticaret Müşteri Hizmetleri Botu - Çıkarım (Inference) Scripti
Eğitilmiş modeli yükler ve kullanıcı sorularına cevap üretir.

Kullanım:
    python scripts/inference.py --soru "Siparişimi nasıl takip ederim?"
    python scripts/inference.py --interactive
"""

import os
import sys
import argparse
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

# Model yolu
MODEL_PATH = os.path.join("models", "berturk-eticaret")

# Cihaz kontrolü
DEVICE = 0 if torch.cuda.is_available() else -1


def load_model(model_path=MODEL_PATH):
    """
    Eğitilmiş modeli ve tokenizer'ı yükler.
    
    Args:
        model_path: Modelin kaydedildiği dizin yolu
        
    Returns:
        pipeline: text2text-generation pipeline
    """
    if not os.path.exists(model_path):
        print(f"❌ Model bulunamadı: {model_path}")
        print("   Önce eğitim scriptini çalıştırın: python scripts/train.py")
        sys.exit(1)
    
    print(f"📂 Model yükleniyor: {model_path}")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
        
        pipe = pipeline(
            "text2text-generation",
            model=model,
            tokenizer=tokenizer,
            device=DEVICE
        )
        
        print("✅ Model başarıyla yüklendi!")
        return pipe
    
    except Exception as e:
        print(f"❌ Model yüklenirken hata: {e}")
        print("\n📌 Modelin henüz eğitilmediğini görüyoruz.")
        print("   Bunun yerine hazır model kullanarak çalışmak ister misiniz?")
        print("   'python scripts/train.py' ile önce eğitimi çalıştırın.")
        sys.exit(1)


def generate_answer(pipeline, question, max_length=128):
    """
    Kullanıcı sorusuna yanıt üretir.
    
    Args:
        pipeline: Yüklenmiş text2text-generation pipeline
        question: Kullanıcı sorusu (string)
        max_length: Maksimum yanıt uzunluğu
        
    Returns:
        str: Üretilen yanıt
    """
    # Soruyu modelin beklediği formata çevir
    input_text = f"soru: {question}"
    
    # Yanıt üret
    result = pipeline(
        input_text,
        max_length=max_length,
        num_beams=4,
        do_sample=True,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        early_stopping=True,
        no_repeat_ngram_size=3
    )
    
    # Yanıtı temizle
    answer = result[0]["generated_text"]
    
    # "cevap: " ön ekini kaldır
    if answer.startswith("cevap: "):
        answer = answer[7:]
    
    # "cevap:" ön ekini kaldır
    if answer.startswith("cevap:"):
        answer = answer[6:]
    
    return answer.strip()


def interactive_chat(pipeline):
    """
    Interaktif sohbet modu.
    Kullanıcı 'çıkış' yazana kadar soru-cevap yapar.
    """
    print("\n" + "=" * 60)
    print("🤖 E-Ticaret Müşteri Hizmetleri Botu'na Hoş Geldiniz!")
    print("=" * 60)
    print("📌 Sipariş, iade, ürün bilgisi ve daha fazlası için sorun!")
    print("📌 Çıkmak için 'çıkış', 'exit' veya 'q' yazın.")
    print("=" * 60)
    
    while True:
        try:
            # Kullanıcıdan soru al
            question = input("\n👤 Siz: ").strip()
            
            # Çıkış kontrolü
            if question.lower() in ["çıkış", "cikis", "exit", "quit", "q"]:
                print("\n👋 Görüşmek üzere! İyi günler dileriz.")
                break
            
            # Boş soru kontrolü
            if not question:
                continue
            
            # Yanıt üret
            print("🤖 Bot düşünüyor...", end="\r")
            answer = generate_answer(pipeline, question)
            
            # Yanıtı göster
            print(f"🤖 Bot: {answer}")
            
        except KeyboardInterrupt:
            print("\n\n👋 Görüşmek üzere!")
            break
        except Exception as e:
            print(f"❌ Hata oluştu: {e}")


def main():
    """Ana fonksiyon - argümanları işler ve uygun modu çalıştırır."""
    parser = argparse.ArgumentParser(
        description="E-Ticaret Müşteri Hizmetleri Botu - Çıkarım"
    )
    
    parser.add_argument(
        "--soru", "-s",
        type=str,
        help="Tek bir soruya yanıt al (ör: --soru 'Siparişimi nasıl takip ederim?')"
    )
    
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Interaktif sohbet modu"
    )
    
    args = parser.parse_args()
    
    # Modeli yükle
    pipe = load_model()
    
    if args.soru:
        # Tek soru modu
        print(f"\n❓ Soru: {args.soru}")
        answer = generate_answer(pipe, args.soru)
        print(f"💬 Cevap: {answer}")
    
    elif args.interactive or len(sys.argv) == 1:
        # Interaktif mod (default)
        interactive_chat(pipe)


if __name__ == "__main__":
    main()