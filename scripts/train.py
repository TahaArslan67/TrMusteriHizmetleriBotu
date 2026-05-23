"""
Türkçe E-Ticaret Müşteri Hizmetleri Botu - Fine-Tuning Scripti
mT5-small modelini e-ticaret soru-cevap verisiyle eğitir.

Kullanım:
    python scripts/train.py
"""

import os
import pandas as pd
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
    pipeline
)
from datasets import Dataset

# Sabitler
# DATA_PATH = os.path.join("data", "eticaret_soru_cevap_genisletilmis.csv")  # Genişletilmiş veri
DATA_PATH = os.path.join("data", "eticaret_soru_cevap.csv")  # Orijinal veri (62 örnek - daha temiz)
MODEL_NAME = "google/mt5-small"
OUTPUT_DIR = os.path.join("models", "berturk-eticaret")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"🖥️  Kullanılan cihaz: {DEVICE}")

# Veriyi yükle
print("📂 Veri yükleniyor...")
df = pd.read_csv(DATA_PATH)
print(f"✅ {len(df)} adet soru-cevap çifti yüklendi.")

# Veri seti hazırlığı
def prepare_data(df):
    """
    Veriyi eğitim için hazırlar:
    - input_text: "soru: [soru]"
    - target_text: "cevap: [cevap]"
    """
    dataset_dict = {
        "input_text": [],
        "target_text": []
    }
    
    for _, row in df.iterrows():
        soru = str(row["soru"]).strip()
        cevap = str(row["cevap"]).strip()
        
        dataset_dict["input_text"].append(f"soru: {soru}")
        dataset_dict["target_text"].append(f"cevap: {cevap}")
    
    return Dataset.from_dict(dataset_dict)

dataset = prepare_data(df)

# Veriyi eğitim ve test olarak ayır
dataset = dataset.train_test_split(test_size=0.1, seed=42)
train_dataset = dataset["train"]
test_dataset = dataset["test"]

print(f"🎯 Eğitim: {len(train_dataset)} örnek")
print(f"🎯 Test: {len(test_dataset)} örnek")

# Tokenizer ve model
print("🧠 Model yükleniyor...")
MODEL_NAME = "google/mt5-small"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, legacy=False)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
model.to(DEVICE)

print(f"✅ Model yüklendi: {MODEL_NAME}")

# Tokenizasyon
def tokenize_function(examples):
    inputs = tokenizer(
        examples["input_text"],
        max_length=128,
        truncation=True,
        padding="max_length"
    )
    
    labels = tokenizer(
        text_target=examples["target_text"],
        max_length=128,
        truncation=True,
        padding="max_length"
    )
    
    inputs["labels"] = labels["input_ids"]
    # -1 olan pad token id'lerini -100 yap (loss hesaplamasında ignore edilsin)
    inputs["labels"] = [
        [-100 if token == tokenizer.pad_token_id else token for token in label]
        for label in inputs["labels"]
    ]
    return inputs

print("🔄 Tokenizasyon yapılıyor...")
# Sadece tokenize edilmiş sütunları tut, raw text sütunlarını kaldır
tokenized_train = train_dataset.map(tokenize_function, batched=True, remove_columns=["input_text", "target_text"])
tokenized_test = test_dataset.map(tokenize_function, batched=True, remove_columns=["input_text", "target_text"])

# Eğitim argümanları
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=50,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    warmup_steps=50,
    weight_decay=0.01,
    learning_rate=3e-4,
    logging_dir=os.path.join(OUTPUT_DIR, "logs"),
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="loss",
    greater_is_better=False,
    report_to="none",
    fp16=False,  # CPU'da fp16 desteklenmez
)

# Data collator
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True,
    label_pad_token_id=-100,
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

# Eğitimi başlat
print("🚀 Eğitim başlıyor...")
print("=" * 50)
trainer.train()

# Modeli kaydet
print("💾 Model kaydediliyor...")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"✅ Model kaydedildi: {OUTPUT_DIR}")

# Test ile değerlendirme
print("\n📊 Model değerlendirmesi:")
print("=" * 50)

# Pipeline oluştur
pipe = pipeline(
    "text2text-generation",
    model=model,
    tokenizer=tokenizer,
    device=0 if torch.cuda.is_available() else -1,
    max_new_tokens=128,
)

# Örnek test soruları
test_sorulari = [
    "soru: Siparişimi nasıl takip ederim?",
    "soru: İade nasıl yapılır?",
    "soru: Ürün ne zaman gelir?",
    "soru: Kredi kartı bilgilerim güvende mi?",
]

print("\n🤖 Model Test Çıktıları:")
for soru in test_sorulari:
    cevap = pipe(
        soru,
        max_new_tokens=128,
        num_beams=4,
        do_sample=False,
        no_repeat_ngram_size=3
    )
    yanit = cevap[0]['generated_text']
    # "cevap: " ön ekini temizle
    if yanit.startswith("cevap: "):
        yanit = yanit[7:]
    elif yanit.startswith("cevap:"):
        yanit = yanit[6:]
    # <extra_id_0> gibi anlamsız tokenları temizle
    yanit = yanit.replace("<extra_id_0>", "").replace("<extra_id_1>", "").replace("<pad>", "").strip()
    print(f"\n❓ {soru.replace('soru: ', '')}")
    print(f"💬 {yanit}")
    print("-" * 40)

print("\n✅ Eğitim tamamlandı!")
print(f"📁 Model şurada: {OUTPUT_DIR}")
print(f"▶️  Çıkarım için: python scripts/inference.py")