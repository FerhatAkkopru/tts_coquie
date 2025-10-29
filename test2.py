import json
import os
import sys
import torch
from TTS.api import TTS

# --- Ayarlar ---
JSON_FILE = "../3_answers/answers.json"
OUTPUT_DIR = "static_audio" # Çıktı klasörü

# 1. Referans Ses Dosyası (Sizin 'deneme.wav' dosyanız)
REFERENCE_AUDIO_PATH = "deneme3.wav" 

# 2. Dil Kodu
LANGUAGE = "tr"

# 3. Model Adı (Sizin modeliniz)
MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
# ----------------

def check_reference_audio():
    """Referans ses dosyasının varlığını kontrol eder."""
    if not os.path.exists(REFERENCE_AUDIO_PATH):
        print(f"\nHATA: Referans ses dosyası '{REFERENCE_AUDIO_PATH}' bulunamadı.")
        print(f"Lütfen '{REFERENCE_AUDIO_PATH}' dosyasının bu script ile aynı dizinde olduğundan emin olun.")
        sys.exit(1)
    print(f"Referans ses dosyası bulundu: '{REFERENCE_AUDIO_PATH}'")

def get_device():
    """CPU kullanır (MPS atlanır)."""
    print("CPU kullanılacak.")
    return "cpu"

def initialize_tts(device):
    """XTTS motorunu yükler."""
    print(f"'{MODEL_NAME}' klonlama modeli yükleniyor...")
    print("Bu işlem ilk çalıştırmada internet bağlantısı gerektirir ve zaman alabilir.")
    try:
        tts = TTS(model_name=MODEL_NAME, progress_bar=True).to(device)
        return tts
    except Exception as e:
        print(f"\nHATA: TTS modeli yüklenemedi. {e}")
        sys.exit(1)

def load_templates():
    """JSON şablon dosyasını okur."""
    try:
        with open(JSON_FILE, "r", encoding="utf-8") as f:
            templates = json.load(f)
        return templates
    except FileNotFoundError:
        print(f"\nHATA: '{JSON_FILE}' dosyası bulunamadı.")
        sys.exit(1)
    except json.JSONDecodeError:
        print(f"\nHATA: '{JSON_FILE}' dosyası geçersiz JSON formatında.")
        sys.exit(1)

def main():
    # 0. Başlangıç kontrolleri
    check_reference_audio()
    device = get_device()

    # 1. TTS Motorunu Yükle
    tts_engine = initialize_tts(device)
    print("XTTS ses klonlama motoru başarıyla yüklendi.")

    # 2. Şablonları Yükle
    templates = load_templates()
    
    # 3. 'static_audio_keys' bölümünü al
    static_texts = templates.get("static_audio_keys")
    if not static_texts:
        print(f"\nHATA: '{JSON_FILE}' içinde 'static_audio_keys' bölümü bulunamadı.")
        sys.exit(1)

    # 4. Çıktı klasörünü oluştur
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Çıktı klasörü: '{OUTPUT_DIR}'")

    print(f"\nToplam {len(static_texts)} adet statik ses (XTTS ile klonlanarak) üretimi başlıyor...")
    print(f"Referans Ses: '{REFERENCE_AUDIO_PATH}'")
    print("NOT: Bu işlem 'glow-tts' modelinden ÇOK DAHA UZUN sürecektir.")

    # 5. Her bir metin için döngü başlat ve ses üret
    count_generated = 0
    count_skipped = 0
    for key, text in static_texts.items():
        output_path = os.path.join(OUTPUT_DIR, f"{key}.wav")
        
        if not os.path.exists(output_path):
            print(f"  Klonlanıyor: {key}.wav ('{text[:40]}...')")
            try:
                # --- ANA DEĞİŞİKLİK ---
                # XTTS'in klonlama için 'speaker_wav' ve 'language' parametrelerine ihtiyacı var
                tts_engine.tts_to_file(
                    text=text,
                    speaker_wav=REFERENCE_AUDIO_PATH,
                    language=LANGUAGE,
                    file_path=output_path
                )
                count_generated += 1
            except Exception as e:
                print(f"    !! HATA ({key}): Ses klonlanamadı. Hata: {e}")
        else:
            # print(f"  Atlanıyor (zaten var): {key}.wav")
            count_skipped += 1

    print("\n--- İşlem Tamamlandı ---")
    print(f"Yeni üretilen (klonlanan) dosya sayısı: {count_generated}")
    print(f"Atlanan (zaten varolan) dosya sayısı: {count_skipped}")
    print(f"Tüm statik ses dosyaları '{OUTPUT_DIR}' klasöründe ('{REFERENCE_AUDIO_PATH}' sesiyle klonlanarak) hazır.")

if __name__ == "__main__":
    main()