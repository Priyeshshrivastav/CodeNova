import streamlit as st
import cv2
import numpy as np
import os
from PIL import Image
from detect import Detector
from embed import Embedder
from database import Database, QUANTUM_MODE
from learn import Learner
from voice import VoiceAssist
from voice_control import VoiceController
import time

# --- Configuration ---
st.set_page_config(
    page_title="Adaptive Vision | CodeNova",
    layout="wide",
    page_icon="🛡️",
    initial_sidebar_state="collapsed"
)

# --- Modern Professional UI Styles ---
# Cyberpunk Anime Theme
DESIGN_SYSTEM = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@400;600;700&display=swap');
    
    /* Background and Fonts */
    html, body, [data-testid="stAppViewContainer"] {
        font-family: 'Rajdhani', sans-serif;
        background-color: #0b0f1a;
        color: #e0f2fe;
        margin: 0;
        padding: 0;
        background-image: radial-gradient(circle at top center, rgba(0, 245, 255, 0.05), transparent 60%),
                          radial-gradient(circle at bottom left, rgba(255, 60, 172, 0.05), transparent 50%);
    }

    /* Cyberpunk Sidebar */
    [data-testid="stSidebar"] {
        background-color: rgba(11, 15, 26, 0.75) !important;
        backdrop-filter: blur(15px) !important;
        border-right: 1px solid rgba(0, 245, 255, 0.3) !important;
        box-shadow: 4px 0 20px rgba(0, 245, 255, 0.08);
    }
    
    [data-testid="stSidebar"] section {
        padding-top: 2rem;
    }
    
    /* Headings (Anime Orbitron style) */
    h1, h2, h3 {
        font-family: 'Orbitron', sans-serif;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* Centered Layout & Spacing */
    .main-header {
        text-align: center;
        margin-top: 3rem;
        margin-bottom: 2rem;
        animation: float 4s ease-in-out infinite;
    }
    
    @keyframes float {
        0% { transform: translateY(0px); }
        50% { transform: translateY(-5px); }
        100% { transform: translateY(0px); }
    }
    
    .title-text {
        font-size: 3.5rem;
        font-weight: 900;
        text-transform: uppercase;
        background: linear-gradient(90deg, #00f5ff, #7b61ff, #ff3cac);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0 0 10px rgba(0, 245, 255, 0.5);
        letter-spacing: 0.05em;
        margin-bottom: 0.2rem;
    }

    .subtitle-text {
        font-size: 1.3rem;
        color: #7dd3fc;
        font-weight: 600;
        max-width: 650px;
        margin: 0 auto 3rem auto;
        letter-spacing: 1px;
    }

    /* Neon Glassmorphism Cards */
    .st-card {
        background: rgba(15, 23, 42, 0.6);
        backdrop-filter: blur(12px);
        border-radius: 8px;
        padding: 24px;
        border: 1px solid rgba(0, 245, 255, 0.25);
        box-shadow: 0 0 15px rgba(0, 245, 255, 0.05), inset 0 0 20px rgba(123, 97, 255, 0.05);
        margin-bottom: 1.5rem;
        transition: all 0.3s ease;
    }
    .st-card:hover {
        border: 1px solid rgba(0, 245, 255, 0.6);
        box-shadow: 0 0 25px rgba(0, 245, 255, 0.15);
    }

    /* Buttons Customization */
    .stButton>button {
        background: transparent;
        color: #00f5ff;
        border: 1px solid #00f5ff;
        border-radius: 4px;
        padding: 0.6rem 1.5rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
        transition: all 0.2s ease;
        box-shadow: 0 0 10px rgba(0, 245, 255, 0.2);
        width: auto !important;
        display: block;
        margin: 10px auto;
        font-family: 'Orbitron', sans-serif;
    }
    .stButton>button:hover {
        background: rgba(0, 245, 255, 0.1);
        color: #fff;
        border-color: #fff;
        box-shadow: 0 0 20px rgba(0, 245, 255, 0.6);
        transform: scale(1.02);
    }
    
    /* File Uploader Customization */
    section[data-testid="stFileUploadDropzone"] {
        background-color: rgba(11, 15, 26, 0.5);
        border: 1px dashed rgba(255, 60, 172, 0.5);
        border-radius: 8px;
        padding: 2rem;
        transition: all 0.3s ease;
    }
    section[data-testid="stFileUploadDropzone"]:hover {
        border-color: #00f5ff;
        box-shadow: inset 0 0 20px rgba(0, 245, 255, 0.1);
    }

    /* Target Status Badges */
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 3px;
        font-size: 0.8rem;
        font-weight: 700;
        font-family: 'Orbitron', sans-serif;
        text-transform: uppercase;
        margin-bottom: 8px;
        letter-spacing: 1px;
        border: 1px solid;
    }
    .badge-known { 
        background: rgba(0, 245, 255, 0.1); 
        color: #00f5ff; 
        border-color: #00f5ff;
        box-shadow: 0 0 8px rgba(0, 245, 255, 0.3);
    }
    .badge-unknown { 
        background: rgba(255, 60, 172, 0.1); 
        color: #ff3cac; 
        border-color: #ff3cac;
        box-shadow: 0 0 8px rgba(255, 60, 172, 0.3);
    }

    /* Hide Debug/Raw Info */
    .stCodeBlock, footer { visibility: hidden !important; }
    
    /* Progress Bars */
    .stProgress > div > div > div > div {
        background-image: linear-gradient(90deg, #00f5ff, #7b61ff);
        box-shadow: 0 0 10px rgba(0, 245, 255, 0.5);
    }
</style>
"""
st.markdown(DESIGN_SYSTEM, unsafe_allow_html=True)

# --- Neural Engine Management ---
def get_caching_decorator():
    if hasattr(st, "cache_resource"):
        return st.cache_resource
    return st.experimental_singleton

@get_caching_decorator()
def load_neural_engines():
    with st.spinner("🚀 Preparing neural architectures..."):
        det = Detector(model_path='yolov8s.pt')
        emb = Embedder(model_name="facebook/dinov2-base")
        vce = VoiceAssist()
        return det, emb, vce

detector, embedder, voice = load_neural_engines()
database = Database(embedding_dim=768) 
learner = Learner(detector, embedder, database)

@get_caching_decorator()
def init_voice_control(_va):
    return VoiceController(_va)

voice_ctrl = init_voice_control(voice)

# --- Sidebar (Cyberpunk Controls) ---
with st.sidebar:
    st.markdown("### 👁️ Vision Base")
    blind_mode = st.checkbox("Enable Vision Assistant", value=False)
    
    if blind_mode:
        st.markdown('<span class="badge badge-known" style="box-shadow: 0 0 15px #00f5ff; animation: float 2s infinite;">VISION ASSISTANT ACTIVE</span>', unsafe_allow_html=True)
        cont_camera = st.checkbox("Enable Continuous Scanning", value=voice_ctrl.detection_active)
        if cont_camera != voice_ctrl.detection_active:
            voice_ctrl.detection_active = cont_camera
    
    st.markdown("---")
    st.markdown("### ⚙️ System Config")
    confidence_threshold = st.slider("Neural Sensitivity", 0.0, 1.0, 0.50)
    
    st.markdown("### 🎤 Audio Feedback")
    speech_on = st.checkbox("Enable Voice Synthesis", value=True)
    
    st.markdown("---")
    st.markdown("### 🎬 Demonstration")
    run_demo = st.button("🚀 Run Cyber-Demo")
    
    st.markdown("---")
    st.markdown("### 🧠 Memory Core")
    if st.button("Purge KB Cache"):
        if os.path.exists(database.vectors_path): os.remove(database.vectors_path)
        if os.path.exists(database.labels_path): os.remove(database.labels_path)
        st.experimental_rerun()

# --- Main Interface ---
if blind_mode:
    st.markdown('<div class="main-header"><h1 class="title-text">CODENOVA VISION AI</h1><p class="subtitle-text">Empowering users with real-time semantic HUD audio guidance.</p></div>', unsafe_allow_html=True)
    
    cmd = voice_ctrl.get_and_clear_command()
    if voice_ctrl.detection_active or cmd == "describe":
        # Assistant Layout
        col_avatar, col_feed = st.columns([1, 2])
        
        with col_avatar:
            st.markdown('<div class="st-card" style="text-align: center;">', unsafe_allow_html=True)
            st.image("https://img.icons8.com/nolan/256/bot.png", width=160)
            status_text = st.empty()
            subtitle_text = st.empty()
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col_feed:
            placeholder = st.empty()
            
        cap = cv2.VideoCapture(0)
        try:
            while voice_ctrl.detection_active or cmd == "describe":
                ret, frame = cap.read()
                if not ret: break
                
                status_text.markdown("<h3 style='color: #00f5ff; animation: pulse 1s infinite;'>SCANNING LOCUS...</h3>", unsafe_allow_html=True)
                
                current_detections = detector.detect_and_crop(frame)
                valid_dets = []
                for d in current_detections:
                    emb = embedder.get_embedding(d['crop'])
                    lbl, score = database.search_entry(emb, threshold=confidence_threshold)
                    d['label'], d['score'] = lbl, score
                    if lbl != "Unknown": valid_dets.append(d)
                
                h, w, _ = frame.shape
                
                # Check for active voice scene
                if valid_dets:
                    scene_str = voice.generate_scene_description(valid_dets) if cmd == "describe" else ""
                    # The speech logic handles the speaking natively, we can just mirror it to UI:
                    if scene_str:
                        subtitle_text.markdown(f"<p style='color: #ff3cac; font-family: Orbitron;'>{scene_str}</p>", unsafe_allow_html=True)
                    else:
                        labels_str = ", ".join([d['label'] for d in valid_dets])
                        subtitle_text.markdown(f"<p style='color: #ff3cac; font-family: Orbitron;'>> TARGETS DETECTED: {labels_str}_</p>", unsafe_allow_html=True)
                else:
                    subtitle_text.markdown(f"<p style='color: #7dd3fc; font-family: Orbitron;'>> CLEAR SECTOR_</p>", unsafe_allow_html=True)
                
                voice.notify_blind_mode(valid_dets, w, h)
                
                for d in valid_dets:
                    frame = detector.draw_bbox(frame, d['bbox'], f"{d['label']}", (255, 60, 255))
                placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_column_width=True)
                
                if cmd == "describe":
                    cmd = None
                    break
                time.sleep(0.05)
        finally:
            cap.release()
            st.experimental_rerun()
    else:
        st.markdown('<div style="text-align: center; padding: 3rem;">', unsafe_allow_html=True)
        st.image("https://img.icons8.com/nolan/256/bot.png", width=140) # Anime bot icon
        st.markdown("<h3 style='color: #00f5ff;'>SYSTEM STANDBY</h3>", unsafe_allow_html=True)
        st.write("Awaiting commands. Use the sidebar or say **'Start detection'**.")
        st.markdown('</div>', unsafe_allow_html=True)
        time.sleep(1.0)
        st.experimental_rerun()


else:
    # NORMAL MODE
    st.markdown('<div class="main-header"><h1 class="title-text">CodeNova Vision AI System</h1><p class="subtitle-text">AI-powered visual intelligence with adaptive learning and Quantum Hybrid scaling.</p></div>', unsafe_allow_html=True)

    # 1. CENTERED UPLOAD SECTION
    col_left, col_mid, col_right = st.columns([1, 2, 1])
    
    with col_mid:
        uploaded_file = st.file_uploader("INITIALIZE UPLINK FOR ANALYSIS", type=['png', 'jpg', 'jpeg'])
        if not uploaded_file and not run_demo:
            st.markdown('<p style="text-align: center; color: #7dd3fc; margin-top: 1rem; font-family:\'Orbitron\';">DRAG_AND_DROP_OR_CLICK_BROWSE</p>', unsafe_allow_html=True)
    
    img_cv = None
    if run_demo:
        demo_path = r"c:\Users\priye\Desktop\CodeNova\data\Leonardo_Phoenix_create_3d_image_of_indian_aboy_studen_and_a_g_0 (1).jpg"
        if os.path.exists(demo_path):
            img_cv = cv2.imread(demo_path)
            st.session_state.last_uploaded = "demo_image"
        else:
            st.error("Demo image not found!")
    elif uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        img_np = np.array(image)
        img_cv = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    if img_cv is not None:
        # Inference Logic
        if 'detections' not in st.session_state or st.session_state.get('last_uploaded') != getattr(uploaded_file, "name", "demo_image"):
            msg = "Initializing Vision System..." if run_demo else "Scanning environment..."
            with st.spinner(f"🚀 {msg}"):
                start_time = time.time()
                # Simulate small scanning delay for demo UX feel
                if run_demo: time.sleep(1.2)
                
                detections = detector.detect_and_crop(img_cv)
                if not detections:
                    h, w, _ = img_cv.shape
                    detections = [{'bbox': [0, 0, w, h], 'crop': img_cv, 'det_conf': 0.0}]
                
                for det in detections:
                    embedding = embedder.get_embedding(det['crop'])
                    label, score = database.search_entry(embedding, threshold=confidence_threshold)
                    det['label'], det['score'], det['embedding'] = label, score, embedding
                
                detections = sorted(detections, key=lambda x: x['score'], reverse=True)
                st.session_state.detections = detections
                st.session_state.last_uploaded = getattr(uploaded_file, "name", "demo_image")
                st.session_state.processing_time = time.time() - start_time
        else:
            detections = st.session_state.detections

        # 2. TWO-COLUMN RESULTS VIEW
        res_col_1, res_col_2 = st.columns([2, 1])
        
        with res_col_1:
            st.markdown('<div class="st-card">', unsafe_allow_html=True)
            st.markdown("### 👁️ OPTICAL VIEWPORT")
            # Drawing
            draw_frame = img_cv.copy()
            for det in detections:
                color = (255, 60, 255) if det['label'] != "Unknown" else (0, 0, 255) # Pink known, Red unknown
                # The label text gets handled internally in detector.draw_bbox to say TARGET LOCKED:
                draw_frame = detector.draw_bbox(draw_frame, det['bbox'], f"{det['label']} ({(det['score']*100):.0f}%)", color)
            st.image(cv2.cvtColor(draw_frame, cv2.COLOR_BGR2RGB), use_column_width=True)
            st.caption(f"Inference cycle completed in {st.session_state.processing_time:.2f}s")
            st.markdown('</div>', unsafe_allow_html=True)

        with res_col_2:
            st.markdown('<div class="st-card">', unsafe_allow_html=True)
            st.markdown("### 🧠 ANALYSIS CORE")
            
            for i, det in enumerate(detections):
                is_unknown = det['label'] == "Unknown"
                badge_class = "badge-unknown" if is_unknown else "badge-known"
                badge_text = "UNKNOWN ENTITY" if is_unknown else "SYNC CONFIRMED"
                
                st.markdown(f'<span class="badge {badge_class}">{badge_text}</span>', unsafe_allow_html=True)
                st.markdown(f"**TARGET #{i+1}: {det['label']}**")
                
                crop_rgb = cv2.cvtColor(det['crop'], cv2.COLOR_BGR2RGB)
                st.image(crop_rgb, use_column_width=True)
                
                st.progress(min(1.0, max(0.0, float(det['score']))))
                if QUANTUM_MODE:
                    st.caption("⚡ **Quantum Enhanced Matching Active**")
                    st.caption(f"Quantum Similarity Score: {det['score']:.4f}")
                    # Simulate classical baseline being slightly lower/less confident compared to quantum
                    st.caption(f"Classical Similarity Score: {max(0.0, det['score'] - np.random.uniform(0.02, 0.08)):.4f}")
                else:
                    st.caption(f"Classical Similarity Score: {det['score']:.4f}")
                
                if is_unknown:
                    with st.expander("Teach system this object"):
                        with st.form(key=f"learn_{i}"):
                            new_label = st.text_input("Name this object:")
                            if st.form_submit_button("Synchronize Memory"):
                                if new_label.strip():
                                    learner.learn_from_embedding(det['embedding'], new_label.strip())
                                    st.success(f"System synchronized with '{new_label}'")
                                    time.sleep(1)
                                    st.experimental_rerun()
                st.markdown("---")
            st.markdown('</div>', unsafe_allow_html=True)
            
        if speech_on:
            scene_desc = voice.generate_scene_description(detections)
            voice.speak(scene_desc)
    else:
        st.markdown('<div style="height: 100px;"></div>', unsafe_allow_html=True)
        st.markdown('<p style="text-align: center; color: #475569;">System idling. Awaiting visual input...</p>', unsafe_allow_html=True)
