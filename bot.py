import json
import os
import pickle
import time
# import subprocess # Artık subprocess'e gerek yok
import io
import sys
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from pydub import AudioSegment
from pydub.playback import play
import threading # Paralel işlem için threading eklendi
import torch     # Coqui için torch gerekli
from TTS.api import TTS # Coqui TTS import

# --- 1. GEREKLİ KÜTÜPHANE KONTROLÜ ---
try:
    import pydub
    import simpleaudio
except ImportError:
    print("HATA: Gerekli kütüphaneler eksik.")
    print("Lütfen 'pip install pydub simpleaudio' komutunu çalıştırın.")
    sys.exit(1)

# --- 2. DOSYA YOLLARI VE AYARLAR ---
# (Yolları kendi klasör yapınıza göre ayarlayın)
FAISS_FILE = "../0_embedding/faiss_index.index"
METADATA_FILE = "../0_embedding/metadata.pkl"
FAKE_DB_FILE = "../2_user_data/user_data.json" 
TEMPLATES_FILE = "../3_answers/answers.json"
# --- DEĞİŞİKLİK: Coqui statik ses klasörü ---
STATIC_AUDIO_DIR = "../4_0_coquie/static_audio" 

# --- DEĞİŞİKLİK: Coqui TTS Ayarları ---
COQUI_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
REFERENCE_AUDIO_PATH = "../4_0_coquie/deneme3.wav" # Referans ses dosyanızın yolu
LANGUAGE = "tr"
# --- DEĞİŞİKLİK: Coqui için Cihaz Ayarı ---
# (Statik sesleri üretirken CPU'ya zorladığımız için burada da CPU kullanıyoruz)
DEVICE = "cpu" 

# NLU Modeli
NLU_MODEL = "intfloat/multilingual-e-large"

# --- 3. "BEYİN" (NLU MOTORU) ---
# (Bu sınıf Piper versiyonuyla aynı, değişiklik yok)
class NLUEngine:
    def __init__(self, model_path, faiss_path, meta_path):
        print("[Ana Sistem] NLU Motoru (e5-large) yükleniyor...")
        try:
            self.model = SentenceTransformer(model_path)
            self.index = faiss.read_index(faiss_path)
            with open(meta_path, "rb") as f:
                self.metadata = pickle.load(f)
        except Exception as e:
            print(f"HATA: NLU motoru yüklenemedi. Dosya yollarını kontrol edin. Hata: {e}")
            sys.exit(1)
        print("[Ana Sistem] NLU Motoru hazır.")

    def find_intent(self, user_query):
        start_time = time.time()
        query_with_prefix = "query: " + user_query
        query_embedding = self.model.encode([query_with_prefix], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)
        D, I = self.index.search(query_embedding, k=1)
        result_index = I[0][0]
        matched_data = self.metadata[result_index]
        score = D[0][0]
        intent = matched_data["cevap"]
        latency = time.time() - start_time
        print(f"\n--- NLU Sonucu (Süre: {latency:.2f}s) ---")
        print(f"  > Sorgu: '{user_query}'")
        print(f"  > Bulunan Niyet: {intent} (Skor: {score:.2f})")
        return intent, score

# --- 4. "SES" (TTS MOTORU VE OYNATICI) - COQUI XTTS VERSİYONU ---
class AudioController:
    # --- DEĞİŞİKLİK: __init__ parametreleri ---
    def __init__(self, tts_engine, reference_audio, language, static_dir):
        self.tts_engine = tts_engine # Dışarıdan gelen Coqui TTS objesi
        self.reference_audio_path = reference_audio
        self.language = language
        self.static_dir = static_dir
        # --- DEĞİŞİKLİK: XTTS'in sample rate'i genellikle 24000 Hz'dir ---
        self.sample_rate = 24000 
        print("[Ana Sistem] Ses Kontrolcüsü (Coqui XTTS) hazır.")

    def get_static_audio(self, key):
        """Statik bir sesi diskten yükler (oynatmaz)."""
        file_path = os.path.join(self.static_dir, f"{key}.wav")
        if not os.path.exists(file_path):
            print(f"!! SES HATA: Statik ses dosyası bulunamadı: {file_path}")
            return None
        try:
            # Pydub'ın sample rate'i otomatik algılamasına izin ver
            return AudioSegment.from_wav(file_path) 
        except Exception as e:
            print(f"HATA: {file_path} yüklenemedi. Hata: {e}")
            return None

    # --- DEĞİŞİKLİK: generate_dynamic_audio fonksiyonu Coqui XTTS kullanacak ---
    def generate_dynamic_audio(self, text):
        """Bir metni Coqui XTTS ile (klonlayarak) seslendirir ve Pydub objesi olarak döndürür."""
        if not text or not text.strip():
            print("[Ses (Dinamik)] Uyarı: Seslendirilecek metin boş.")
            return None

        print(f"[Ses (Dinamik)] Üretiliyor... (Arka Plan): '{text}'")
        start_time = time.time()
        
        try:
            # Coqui TTS'in tts() metodu waveform'u (list of ints) döndürür
            wav_list = self.tts_engine.tts(
                text=text,
                speaker_wav=self.reference_audio_path,
                language=self.language
            )
            
            if not wav_list:
                 print("!! HATA: Coqui TTS ses verisi üretmedi (boş liste).")
                 return None

            # Listeyi NumPy array'e çevir (float32 formatında olmalı)
            # Coqui'nin normalize edip etmediğine bağlı olarak scale gerekebilir, 
            # ancak genelde -1 ile 1 arasındadır.
            wav_np = np.array(wav_list, dtype=np.float32)

            # NumPy array'i Pydub AudioSegment'e çevir
            # Önemli: sample_width=4 (float32 için), channels=1 (mono)
            sound = AudioSegment(
                wav_np.tobytes(), 
                frame_rate=self.sample_rate,
                sample_width=4, # 32-bit float için 4 byte
                channels=1
            )

            latency = time.time() - start_time
            print(f"[Ses (Dinamik)] Üretildi. (Süre: {latency:.2f}s)")
            return sound
            
        except Exception as e:
            print(f"!! HATA: Dinamik TTS (Coqui XTTS) başarısız oldu: {e}")
            import traceback
            traceback.print_exc() # Detaylı hata için
            return None

    def play_audio_segment(self, audio_segment):
        """Verilen bir Pydub AudioSegment objesini oynatır."""
        if audio_segment:
            try:
                play(audio_segment)
            except Exception as e:
                print(f"!! HATA: Ses oynatılamadı: {e}")

# --- 5. VERİTABANI VE ŞABLON YÖNETİCİSİ ---
# (Bu bölüm Piper versiyonuyla aynı, değişiklik yok)
def load_json(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"HATA: Kritik dosya bulunamadı: {file_path}")
        sys.exit(1)
    except json.JSONDecodeError:
        print(f"HATA: JSON dosyası bozuk: {file_path}")
        sys.exit(1)

def get_polite_name(first_name):
    if not first_name: return ""
    if first_name.lower() in ['elif', 'ayşe', 'fatma', 'zeynep', 'emine', 'hatice', 'sibel', 'merve', 'derya', 'leyla', 'selma']:
        return f"{first_name} Hanım"
    else:
        return f"{first_name} Bey"

# --- DEĞİŞİKLİK: get_audio_job fonksiyonu Coqui AudioController kullanacak ---
# (Fonksiyonun içi aynı kalıyor, sadece çağrılan 'audio_controller' objesi farklı olacak)
def get_audio_job(token, customer_data, audio_controller):
    """Verilen token'a göre ses objesini (Pydub) hazırlar."""
    token_type = token.get("type")
    
    if token_type == "static":
        return audio_controller.get_static_audio(token.get("key"))
        
    elif token_type == "dynamic":
        data_key = token.get("value")
        text_to_say = customer_data.get(data_key)
        
        if data_key == "customer_name_polite":
            text_to_say = get_polite_name(customer_data.get("firstName"))
            
        return audio_controller.generate_dynamic_audio(str(text_to_say))
    return None

# --- 6. ANA DİYALOG YÖNETİCİSİ (COQUI XTTS VERSİYONU) ---
def main():
    # --- DEĞİŞİKLİK: Coqui TTS Motorunu Yükle ---
    print("[Ana Sistem] Coqui XTTS Motoru yükleniyor (CPU)...")
    try:
        tts_engine = TTS(model_name=COQUI_MODEL, progress_bar=True).to(DEVICE)
        print("[Ana Sistem] Coqui XTTS Motoru hazır.")
    except Exception as e:
        print(f"HATA: Coqui TTS motoru yüklenemedi: {e}")
        print("Lütfen kütüphane kurulumlarını ve model adını kontrol edin.")
        # ÖNEMLİ: transformers==4.36.2 sürümünün kurulu olduğundan emin olun.
        sys.exit(1)

    # Motorları ve verileri yükle
    nlu = NLUEngine(NLU_MODEL, FAISS_FILE, METADATA_FILE)
    # --- DEĞİŞİKLİK: AudioController'a Coqui objesini ve ayarları ver ---
    audio = AudioController(tts_engine, REFERENCE_AUDIO_PATH, LANGUAGE, STATIC_AUDIO_DIR)
    db = load_json(FAKE_DB_FILE)
    templates = load_json(TEMPLATES_FILE)
    
    print("\n" + "="*50)
    print("      ON-PREMISE KARGO BOTU (Faz 4.3 - Coqui XTTS Loop)      ") # Versiyonu güncelledim
    print("="*50)

    current_customer_id = None

    while True:
        try:
            if not current_customer_id:
                current_customer_id = input(f"\n(Sistem) Simüle edilecek Müşteri ID'si girin (örn: 1, 101, 201, 401, q=çıkış): ").strip()
                if current_customer_id.lower() == 'q': break
            
            customer_data = db.get(current_customer_id)
            if not customer_data:
                print(f"(Sistem) HATA: {current_customer_id} ID'li müşteri bulunamadı.")
                current_customer_id = None; continue
                
            print(f"(Sistem) Müşteri '{customer_data['firstName']}' (Durum: {customer_data['deliveryStatus']}) simüle ediliyor.")

            user_query = input(f"Soru (STT Metni): ").strip().lower()
            if not user_query: continue
            if user_query == 'q': break
            if user_query == 'exit': current_customer_id = None; continue

            query_start_time = time.time()

            # --- 1. NLU ("Beyin") ---
            intent, score = nlu.find_intent(user_query)
            if intent == "INTENT_DELIVERY_TIME": intent = "INTENT_STATUS_TRACKING"

            # --- 2. Cevap Şablonunu Bul ---
            # (Bu bölüm Piper versiyonuyla aynı, .copy() dahil)
            response_flow = [] 
            original_flow_list = [] 
            if intent in templates["intent_responses"]:
                intent_template = templates["intent_responses"][intent]
                if intent == "INTENT_STATUS_TRACKING":
                    customer_status = customer_data["deliveryStatus"]
                    if customer_status in intent_template:
                        if customer_status == "DELIVERY_FAILED":
                            if customer_data.get("rescheduledDeliveryDate"):
                                original_flow_list = intent_template[customer_status]["with_reschedule"].copy() 
                            else:
                                original_flow_list = intent_template[customer_status]["no_reschedule"].copy()
                        else:
                            original_flow_list = intent_template[customer_status].copy() 
                else:
                    original_flow_list = intent_template.get("default", []).copy()
            if not original_flow_list:
                print("(Sistem) Uyarı: Uygun cevap şablonu bulunamadı. Fallback oynatılıyor.")
                original_flow_list = templates["general_flow"]["fallback_cannot_understand"].copy()
            response_flow = original_flow_list
            
            # --- 3. PARALEL SES ÜRETİMİ VE OYNATMA (REVISED LOGIC) ---
            print("\n--- Cevap Akışı Başlıyor ---")
            
            # FCR token'ını ayrı al
            fcr_token = templates["general_flow"]["closing_fcr"][0].copy() 

            current_audio_segment = None
            prepare_next_thread = None
            prepare_next_result = {} 

            # İlk parçayı hazırlamak için thread başlat
            if response_flow: 
                prepare_next_thread = threading.Thread(
                    target=lambda: prepare_next_result.update({
                        "audio": get_audio_job(response_flow[0], customer_data, audio) # 'audio' objesi artık Coqui kullanıyor
                    })
                )
                prepare_next_thread.start()

            # Ana oynatma döngüsü (FCR hariç)
            for i in range(len(response_flow)):
                # Bir önceki iterasyonda hazırlanan sesi almak için bekle
                if prepare_next_thread:
                    prepare_next_thread.join() 
                    current_audio_segment = prepare_next_result.get("audio")

                # Bir sonraki parçayı hazırlamak için YENİ thread başlat (eğer varsa)
                prepare_next_thread = None 
                if i + 1 < len(response_flow):
                    prepare_next_result = {} 
                    prepare_next_thread = threading.Thread(
                        target=lambda: prepare_next_result.update({
                             "audio": get_audio_job(response_flow[i+1], customer_data, audio) # 'audio' objesi artık Coqui kullanıyor
                        })
                    )
                    prepare_next_thread.start() 
                
                # Mevcut sesi OYNAT
                if current_audio_segment:
                    print(f"[Ses (Oynatılıyor)] Token {i}: {response_flow[i].get('key') or response_flow[i].get('value')}")
                    audio.play_audio_segment(current_audio_segment)
                else:
                    print(f"[Ses] Uyarı: Token {i} ({response_flow[i].get('key') or response_flow[i].get('value')}) için ses üretilemedi/yüklendi.")

            # --- DÖNGÜ BİTTİ ---
            
            # Döngü bittikten sonra, FCR token'ını üret ve çal
            print(f"[Ses (Hazırlanıyor)] Son Token: {fcr_token.get('key')}")
            fcr_audio_segment = get_audio_job(fcr_token, customer_data, audio) # 'audio' objesi artık Coqui kullanıyor
            if fcr_audio_segment:
                print(f"[Ses (Oynatılıyor)] Son Token: {fcr_token.get('key')}")
                audio.play_audio_segment(fcr_audio_segment)
            else:
                 print(f"[Ses] Uyarı: Son token ({fcr_token.get('key')}) için ses üretilemedi/yüklendi.")

            total_latency = time.time() - query_start_time
            print(f"--- Sorgu Tamamlandı (Toplam Süre: {total_latency:.2f}s) ---")

        except (KeyboardInterrupt, EOFError):
            print("\n(Sistem) Çıkış yapılıyor...")
            break
        except Exception as e:
            print(f"\n(Sistem) BEKLENMEDİK HATA: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    # --- Dosya Yolu Kontrolleri ---
    if not os.path.exists(REFERENCE_AUDIO_PATH):
         print(f"HATA: Coqui referans ses dosyası bulunamadı: {os.path.abspath(REFERENCE_AUDIO_PATH)}")
         sys.exit(1)
    if not (os.path.exists(FAISS_FILE) and os.path.exists(METADATA_FILE)):
        print(f"HATA: NLU dosyaları bulunamadı.")
        sys.exit(1)
    if not os.path.exists(FAKE_DB_FILE):
        print(f"HATA: Fake database bulunamadı: {os.path.abspath(FAKE_DB_FILE)}")
        sys.exit(1)
    if not os.path.exists(TEMPLATES_FILE):
        print(f"HATA: Cevap şablonları bulunamadı: {os.path.abspath(TEMPLATES_FILE)}")
        sys.exit(1)
    if not os.path.exists(STATIC_AUDIO_DIR):
        print(f"HATA: Coqui statik ses klasörü bulunamadı: {os.path.abspath(STATIC_AUDIO_DIR)}")
        print("Lütfen Coqui için 'generate_static_audio.py' script'ini (CPU ile) çalıştırdığınızdan emin olun.")
        sys.exit(1)

    main()