import cv2
import numpy as np
import tensorflow as tf
import google.generativeai as genai
import time
import pygame
import os
import customtkinter as ctk 
from collections import deque
from tensorflow.keras.applications.resnet50 import preprocess_input

from dotenv import load_dotenv
load_dotenv()

# --- CONFIGURATION ---
MODEL_PATH = 'study_buddy_resnet_final.keras'
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
ALERT_SOUND_PATH = "alert.wav"

# --- MODEL SELECTION ---
CHOSEN_MODEL = "models/gemini-2.5-flash"

# --- SETTINGS ---
# Cooldown: Minimum seconds between AI interactions (Prevents spamming)
INTERACTION_COOLDOWN = 60 

# Thresholds (Sensitivity)
THRESH_LOOKING_AWAY = 0.05
THRESH_DROWSY = 0.08
THRESH_CONFUSED = 0.01   
THRESH_FRUSTRATED = 0.01 

# --- INITIALIZATION ---
try:
    genai.configure(api_key=GEMINI_API_KEY)
    gemini_model = genai.GenerativeModel(CHOSEN_MODEL)
except Exception as e:
    print(f"[ERROR] Gemini Config: {e}")

pygame.mixer.init()

print("[INFO] Loading Brain...")
model = tf.keras.models.load_model(MODEL_PATH)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

labels = {0: 'Bored', 1: 'Confused', 2: 'Drowsy', 3: 'Focused', 4: 'Frustrated', 5: 'Looking_Away'}

# --- VARIABLES ---
# Buffer increased to 20: You must look confused for ~1 full second (not just a glitch)
state_buffer = deque(maxlen=20) 
is_interacting = False 
calibrated = False
baseline_preds = np.zeros(6)
calibration_frames = 0
MAX_CALIBRATION_FRAMES = 30
no_face_frames = 0
last_alert_time = 0
last_interaction_time = 0 # Tracks when we last spoke to Gemini

# --- UI THEME CONFIG ---
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("dark-blue")

# --- HELPER FUNCTIONS ---

def play_sound_alert():
    global last_alert_time
    if time.time() - last_alert_time > 5: 
        try:
            if os.path.exists(ALERT_SOUND_PATH):
                pygame.mixer.music.load(ALERT_SOUND_PATH)
                pygame.mixer.music.play()
            else:
                print("\a")
        except:
            pass
        last_alert_time = time.time()

def show_modern_summary(topic, summary, title="Study Buddy"):
    """
    Displays the answer in a high-quality window.
    """
    app = ctk.CTk()
    app.title(title)
    app.geometry("600x550")
    app.attributes('-topmost', True) 
    
    app.grid_columnconfigure(0, weight=1)
    app.grid_rowconfigure(1, weight=1)

    # Header
    header_color = "#1f538d" if "Summary" in title else "#8d1f53" # Blue for summary, Red/Pink for Fun
    header = ctk.CTkFrame(app, corner_radius=10, fg_color=header_color)
    header.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="ew")
    
    title_lbl = ctk.CTkLabel(header, text=f"TOPIC: {topic.upper()}", font=("Roboto Medium", 20, "bold"), text_color="white")
    title_lbl.pack(padx=20, pady=15)

    # Content
    textbox = ctk.CTkTextbox(app, font=("Roboto", 16), wrap="word", corner_radius=10)
    textbox.grid(row=1, column=0, padx=20, pady=10, sticky="nsew")
    textbox.insert("0.0", summary)
    textbox.configure(state="disabled") 

    # Close Button
    def close_app():
        app.quit()   
        app.destroy() 

    btn = ctk.CTkButton(app, text="Got it! Resume Study", command=close_app, height=50, font=("Roboto Medium", 16))
    btn.grid(row=2, column=0, padx=20, pady=20, sticky="ew")

    app.mainloop()

def gemini_interaction(mode="confusion"):
    """
    Handles both Confusion (Help) and Boredom (Engagement).
    mode: "confusion" or "boredom"
    """
    global is_interacting, last_interaction_time
    is_interacting = True
    
    print(f"\n[UI] Triggering {mode.upper()} Interaction...")
    
    # 1. Determine Dialog Text
    if mode == "confusion":
        prompt_text = "You look confused.\nWhat topic should I explain?"
        window_title = "Confusion Helper"
    else:
        prompt_text = "You look bored.\nWhat topic can I make more interesting?"
        window_title = "Boredom Buster"

    # 2. Get Input
    dialog = ctk.CTkInputDialog(text=prompt_text, title=window_title)
    topic = dialog.get_input()
    
    if topic:
        try:
            print(f"[AI] Thinking about '{topic}'...")
            
            # 3. Create Specific Gemini Prompt
            if mode == "confusion":
                system_prompt = f"The student is confused about '{topic}'. Explain it simply in 3 clear bullet points."
                result_title = "Study Summary"
            else:
                # Boredom Mode: Ask for something fun/gamified
                system_prompt = f"The student is bored with '{topic}'. Explain it in a mind-blowing, fun, or gamified way to re-engage them. Keep it short (3 sentences)."
                result_title = "Engagement Boost"

            response = gemini_model.generate_content(system_prompt)
            summary = response.text.replace("*", "•")
            
            # 4. Show Result
            show_modern_summary(topic, summary, title=result_title)
            
            # Reset Cooldown ONLY if we successfully interacted
            last_interaction_time = time.time()
            
        except Exception as e:
            print(f"[ERROR] Gemini Failed: {e}")
            
    is_interacting = False
    state_buffer.clear()
    print("[UI] Resuming Video Feed...")

# --- MAIN LOOP ---
cap = cv2.VideoCapture(0)
prediction_buffer = deque(maxlen=5)

print("[INFO] Study Buddy Active. Please sit still for calibration...")

while True:
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    # --- LOGIC 1: LOOKING AWAY (Still triggers Alarm) ---
    if len(faces) == 0:
        no_face_frames += 1
        if calibrated and no_face_frames > 15:
            cv2.putText(frame, "LOOKING AWAY!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            play_sound_alert()
    else:
        no_face_frames = 0

    for (x, y, w, h) in faces:
        if x < 0 or y < 0 or x+w > frame.shape[1] or y+h > frame.shape[0]: continue
        
        face_roi = frame[y:y+h, x:x+w]
        if face_roi.size == 0: continue

        try:
            # PREPROCESS
            resized = cv2.resize(face_roi, (224, 224))
            resized_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            img_array = tf.keras.preprocessing.image.img_to_array(resized_rgb)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = preprocess_input(img_array)

            # PREDICT
            raw_preds = model.predict(img_array, verbose=0)[0]

            # --- PHASE A: CALIBRATION ---
            if not calibrated:
                progress = int((calibration_frames / MAX_CALIBRATION_FRAMES) * w)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                cv2.rectangle(frame, (x, y-10), (x+progress, y-5), (0, 255, 0), -1)
                
                status_text = f"CALIBRATING: {calibration_frames}/{MAX_CALIBRATION_FRAMES}"
                cv2.putText(frame, status_text, (x, y-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                
                baseline_preds += raw_preds
                calibration_frames += 1

                if calibration_frames >= MAX_CALIBRATION_FRAMES:
                    baseline_preds /= MAX_CALIBRATION_FRAMES
                    print(f"\n[INFO] CALIBRATION DONE! Baseline: {np.round(baseline_preds, 2)}")
                    calibrated = True
                    print("\a") 
                continue 

            # --- PHASE B: WATERFALL LOGIC ---
            relative_scores = raw_preds - baseline_preds
            prediction_buffer.append(relative_scores)
            avg_rel = np.mean(prediction_buffer, axis=0)

            state = "Focused"
            color = (0, 255, 0)

            # PRIORITY CHECK
            if avg_rel[5] > THRESH_LOOKING_AWAY:
                state = "Looking_Away"
                color = (0, 0, 255)
            elif avg_rel[2] > THRESH_DROWSY:
                state = "Drowsy"
                color = (0, 0, 255)
            elif avg_rel[1] > THRESH_CONFUSED:
                state = "Confused"
                color = (0, 255, 255)
            elif avg_rel[4] > THRESH_FRUSTRATED:
                state = "Frustrated"
                color = (0, 255, 255)
            elif avg_rel[0] > 0.10:
                state = "Bored"
                color = (255, 165, 0) # Orange for Bored

            # DRAW UI
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, state, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            
            # --- TRIGGERS ---
            
            # 1. IMMEDIATE ALARMS (Sleep / Look Away)
            if state in ['Drowsy', 'Looking_Away']:
                cv2.putText(frame, "WAKE UP!", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                play_sound_alert()

            # 2. AI INTERACTION (Confusion OR Boredom)
            if not is_interacting:
                state_buffer.append(state)
                
                # Check Time Cooldown (Has it been 60s since last help?)
                if (time.time() - last_interaction_time) > INTERACTION_COOLDOWN:
                    
                    # CASE A: CONFUSION HELP
                    # Must be sustained for ~15 frames (heavily filtered)
                    if state in ['Confused', 'Frustrated']:
                         if state_buffer.count('Confused') + state_buffer.count('Frustrated') > 15:
                             gemini_interaction(mode="confusion")

                    # CASE B: BOREDOM ENGAGEMENT
                    # Must be sustained for ~15 frames
                    elif state == 'Bored':
                         if state_buffer.count('Bored') > 15:
                             gemini_interaction(mode="boredom")

        except Exception as e:
            pass

    cv2.imshow('AI Study Buddy', frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'): break
    if key == ord('c'): calibrated = True

cap.release()
cv2.destroyAllWindows()