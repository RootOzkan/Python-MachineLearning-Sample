import gymnasium as gym
import numpy as np  # NumPy kütüphanesini 'np' kısaltmasıyla import ediyoruz
import time 

# --- Adım 2: Çevreyi Kurmak ---
# render_mode="human" -> Eğitimi GÖRMEK için açın.
# render_mode=None    -> Eğitimi HIZLANDIRMAK için 'None' yapın veya bu satırı silin.
#                       (Eğitim 10000 bölüm süreceği için 'None' yapmanız tavsiye edilir)
env = gym.make("FrozenLake-v1", is_slippery=False, render_mode="human") 

# --- Adım 3: Q-Tablosunu (Beyni) Oluşturmak ---

# 1. Çevreden (env) boyutları (state ve action sayısı) alıyoruz.
state_space_size = env.observation_space.n
action_space_size = env.action_space.n

print(f"Durum (State) Sayısı: {state_space_size}")  # Çıktı: 16
print(f"Eylem (Action) Sayısı: {action_space_size}") # Çıktı: 4

# 2. Q-Tablosunu (16x4 boyutunda) içi 0.0'larla dolu olarak oluşturuyoruz.
q_table = np.zeros((state_space_size, action_space_size))

# 3. Oluşturduğumuz Q-Tablosunu (beyni) ve boyutunu kontrol edelim.
print("\n--- Başlangıçtaki Boş Q-Tablosu (Beyin) ---")
print(q_table)

# --- Adım 4: Hiperparametreleri ve Eğitim Döngüsünü Oluşturmak ---

# --- BÖLÜM 4.1: HİPERPARAMETRELER (AJAN'IN ÖĞRENME AYARLARI) ---
num_episodes = 10000  
max_steps_per_episode = 100  
learning_rate = 0.1  
discount_factor = 0.99 
epsilon = 1.0  
max_epsilon = 1.0 
min_epsilon = 0.01
epsilon_decay_rate = 0.001 

print("\n--- Eğitim Başlıyor... ---")
# Eğer 'render_mode="human"' ise, başlamadan önce 2 saniye bekle
if env.render_mode == "human":
    print("Görsel modda eğitim başlıyor (yavaş olabilir)...")
    time.sleep(2) 
else:
    print("Eğitim 'render_mode=None' modunda başlıyor (hızlı)...")

# --- BÖLÜM 4.2: EĞİTİM DÖNGÜSÜ ---
for episode in range(num_episodes):
    
    # Ajanı 'S' (Başlangıç) karesine geri koy
    state, info = env.reset()
    done = False
    
    # Bir oyun içindeki adımlar
    for step in range(max_steps_per_episode):
        
        # --- Eylem Seçimi (Epsilon-Greedy Stratejisi) ---
        exploration_vs_exploitation_tradeoff = np.random.uniform(0, 1)
        
        # EĞER (rastgele sayı < epsilon) ise -> "KEŞFET" (Explore)
        if exploration_vs_exploitation_tradeoff < epsilon:
            action = env.action_space.sample() # Rastgele eylem
        # DEĞİLSE -> "SÖMÜR" (Exploit)
        else:
            action = np.argmax(q_table[state, :]) # En iyi eylem
            
        # --- Seçilen Eylemi Gerçekleştirme ---
        new_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # --- BÖLÜM 4.3: Q-TABLOSUNU GÜNCELLEME (BELLMAN DENKLEMİ) ---
        
        # 1. Eski Değer
        old_q_value = q_table[state, action]
        
        # 2. Gelecekteki Max Ödül
        max_future_q = np.max(q_table[new_state, :])
        
        # 3. Yeni Değeri Hesapla (Bellman Denklemi)
        new_q_value = old_q_value + learning_rate * (reward + discount_factor * max_future_q - old_q_value)
        
        # 4. Beyni Güncelle
        q_table[state, action] = new_q_value
        
        # --- Döngü İçin Son Adımlar ---
        state = new_state
        
        if done == True:
            break # İç döngüden (step) çık, yeni oyuna (episode) başla
            
    # --- Oyun (Episode) Bittiğinde ---
    # Epsilon'u azalt (gelecekte daha az keşfet, daha çok sömür)
    epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-epsilon_decay_rate * episode)

# --- BÖLÜM 4.4: EĞİTİM BİTTİĞİNDE ---
env.close()
print("\n--- ✅ Eğitim Tamamlandı! ---")
print("Ajan'ın 'beyni' (Eğitilmiş Q-Tablosu) aşağıdadır:")
print(q_table)