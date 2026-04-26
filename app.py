import streamlit as st
import cv2
import numpy as np
from skimage.feature import hog
import joblib
import os
from datetime import datetime
from fpdf import FPDF
import base64
import json
import hashlib


# ================= FOLDERS =================
UPLOAD_FOLDER = "uploads"
REPORT_FOLDER = "report"
USER_FILE = "users.json"
HISTORY_FILE = "history.json"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

# ================= BACKGROUNDS =================
LOGIN_BG = "assets/background.jpg"
HOME_BG = "assets/home_pg.jpg"

def set_bg(img):
    if not os.path.exists(img):
        return
    with open(img, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    st.markdown(f"""
    <style>
    .stApp {{
        background: url("data:image/jpg;base64,{encoded}") no-repeat center center fixed;
        background-size: cover;
    }}
    </style>
    """, unsafe_allow_html=True)

# ================= GLOBAL STYLING =================
st.markdown("""
<style>

/* ===== GLOBAL FONT ===== */
.stApp {
    font-family: "Segoe UI", sans-serif;
}


/* ===== HEADINGS ===== */

h1 {
    color: #FFFFFF !important;
    font-weight: 800 !important;
}

h2, h3, h4 {
    color: #E6F7FF !important;
    font-weight: 700 !important;
}


/* ===== NORMAL TEXT ===== */

p {
    color: #FFFFFF !important;
    font-size: 16px;
}


/* ===== LABELS ===== */

label {
    color: #B8F1FF !important;
    font-weight: 600 !important;
}


/* ===== INPUT FIELDS ===== */

input, textarea {
    color: #000000 !important;
    background-color: #FFFFFF !important;
    border-radius: 10px !important;
    padding: 8px !important;
    border: none !important;
}


/* ===== BUTTONS ===== */

button {
    background-color: #FFB703 !important;
    color: #000000 !important;
    border-radius: 14px !important;
    font-weight: 700 !important;
    padding: 10px 20px !important;
    border: none !important;
}

button:hover {
    background-color: #ffd166 !important;
}


/* ===== FILE UPLOADER BOX ===== */

section[data-testid="stFileUploader"] {
    background-color: #f4f6f8 !important;
    border-radius: 14px !important;
    padding: 16px !important;
    border: 2px dashed #FFB703 !important;
}


/* ===== DRAG & DROP TEXT (FIXED) ===== */

section[data-testid="stFileUploader"] div,
section[data-testid="stFileUploader"] span,
section[data-testid="stFileUploader"] small,
section[data-testid="stFileUploader"] p {
    color: #1a1a1a !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}


/* ===== REMOVE STREAMLIT SHADOW CLUTTER ===== */

section[data-testid="stFileUploader"] > div {
    background: transparent !important;
}

</style>
""", unsafe_allow_html=True)



# ================= SESSION =================
if "page" not in st.session_state:
    st.session_state.page = "login"

# ================= USERS =================
def hash_pwd(p): return hashlib.sha256(p.encode()).hexdigest()

def load_users():
    if not os.path.exists(USER_FILE):
        with open(USER_FILE,"w") as f:
            json.dump({}, f)
    with open(USER_FILE) as f:
        return json.load(f)

def save_users(u):
    with open(USER_FILE,"w") as f:
        json.dump(u,f,indent=4)

def add_user(u,p):
    users = load_users()
    if u in users: return False
    users[u] = hash_pwd(p)
    save_users(users)
    return True

def verify_user(u,p):
    users = load_users()
    return u in users and users[u] == hash_pwd(p)

# ================= MODELS =================
svm = rf = None
if os.path.exists("models/svm_model.pkl"):
    svm = joblib.load("models/svm_model.pkl")
if os.path.exists("models/rf_model.pkl"):
    rf = joblib.load("models/rf_model.pkl")
# ================= VIDEO MODEL (XGBOOST) =================
xgb_video = None
if os.path.exists("video_models/xgb_video.pkl"):
    xgb_video = joblib.load("video_models/xgb_video.pkl")


# ================= FEATURES =================
def extract_features(p):
    img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (128,128))
    return hog(img,12,(8,8),(3,3)).reshape(1,-1)
# ================= VIDEO FEATURES =================
def extract_video_features(video_path, frame_gap=15, max_frames=30):
    cap = cv2.VideoCapture(video_path)
    feats = []
    count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if count % frame_gap == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (128, 128))

            feat = hog(
                gray,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm="L2-Hys"
            )

            feats.append(feat)

            if len(feats) >= max_frames:
                break

        count += 1

    cap.release()
    return np.array(feats)

# ================= PDF =================
class PDF(FPDF):
    def header(self):
        self.set_font("Arial","B",16)
        self.cell(0,10,"Deepfake Detection Report",ln=True,align="C")

def generate_pdf(img,res,model,conf):
    path = os.path.join(REPORT_FOLDER,"report.pdf")
    pdf = PDF()
    pdf.add_page()
    pdf.image(img,60,30,80)
    pdf.ln(90)
    pdf.set_font("Arial","",14)
    pdf.cell(0,10,f"Prediction: {res}",ln=True)
    pdf.cell(0,10,f"Model: {model}",ln=True)
    pdf.cell(0,10,f"Confidence: {conf*100:.2f}%",ln=True)
    pdf.cell(0,10,f"Time: {datetime.now()}",ln=True)
    pdf.output(path)
    return path
def generate_heatmap(image_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    heatmap = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
    blended = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
    return blended
def save_history(user, file_name, result, confidence):
    history = []
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE) as f:
            history = json.load(f)

    history.append({
        "user": user,
        "file": file_name,
        "result": result,
        "confidence": float(confidence),
        "time": str(datetime.now())
    })

    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=4)


# =================================================
# ================= LOGIN =========================
# =================================================
st.markdown("""
    <style>
    .overlay{background:rgba(0,0,0,0.65);padding:60px;border-radius:24px;max-width:1200px;margin:auto;}
    .glass{background:rgba(255,255,255,0.12);backdrop-filter:blur(12px);padding:26px;border-radius:18px;}
    .hero{text-align:center;font-size:38px;color:white;font-weight:800;}
    </style>
    """, unsafe_allow_html=True)
if st.session_state.page == "login":
    set_bg(LOGIN_BG)

    st.title("🔐 Deepfake Detection ")

    t1,t2 = st.tabs(["LOGIN","SIGNUP"])

    with t2:
        u = st.text_input("NEW USERNAME")
        p = st.text_input("NEW PASSWORD", type="password")
        if st.button("SIGNUP"):
            st.success("Account created!") if add_user(u,p) else st.error("User exists")

    with t1:
        u = st.text_input("USERNAME")
        p = st.text_input("PASSWORD", type="password")
        if st.button("LOGIN"):
            if verify_user(u,p):
                st.session_state.page="home"
                st.rerun()
            else:
                st.error("Invalid credentials")

# =================================================
# ================= HOME ==========================
# =================================================
elif st.session_state.page == "home":
    set_bg(HOME_BG)

    st.markdown("""
    <style>
    .overlay{background:rgba(0,0,0,0.65);padding:60px;border-radius:24px;max-width:1200px;margin:auto;}
    .glass{background:rgba(255,255,255,0.12);backdrop-filter:blur(12px);padding:26px;border-radius:18px;}
    .hero{text-align:center;font-size:38px;color:white;font-weight:800;}
    .sub{text-align:center;font-size:30px;color:white;margin-bottom:40px;}
    </style>
    """, unsafe_allow_html=True)

    l,m,r1,r2 = st.columns([40,12,12,12])

    with l:
        st.markdown("<div class='hero'>Deepfake Detection Platform</div>", unsafe_allow_html=True)
        st.markdown("<div class='sub'>AI Powered Media Verification</div>", unsafe_allow_html=True)

    
    with m:
     if st.button("📤 Detect Image"):
        st.session_state.page = "upload"
        st.rerun()

    with r1:
     if st.button("🎥 Detect Video"):
        st.session_state.page = "video"
        st.rerun()

    with r2:
        if st.button("🚪 Logout"):
            st.session_state.page="login"; st.rerun()


    c1,c2,c3 = st.columns(3)

    with c1:
        st.markdown("<div class='glass'><h3>🔍 Smart AI</h3><p>Advanced deepfake detection algorithms</p></div>", unsafe_allow_html=True)
    with c2:
        st.markdown("<div class='glass'><h3>⚡ Fast Results</h3><p>Instant predictions with confidence</p></div>", unsafe_allow_html=True)
    with c3:
        st.markdown("<div class='glass'><h3>🔐 Secure</h3><p>Protects against misinformation</p></div>", unsafe_allow_html=True)

    st.markdown("""
    <div class="glass" style="margin-top:35px;">
    <h2>About</h2>
    <p>
    This system detects AI-generated and manipulated images using machine learning.
    It ensures digital authenticity and prevents cyber fraud.With the rapid growth of deepfake technology, digital media manipulation has become a serious threat, leading to misinformation, identity fraud, and security risks. This system provides a fast, reliable, and user-friendly solution to verify image authenticity and support digital trust.

    The platform enables users to upload images, receive real-time predictions, view confidence scores, and download detailed analysis reports, making it suitable for cybersecurity applications, media verification, and academic research. 
    </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

# =================================================
# ================= IMAGE ========================
# =================================================
elif st.session_state.page=="upload":
    set_bg(HOME_BG)

    st.title("📤 Upload Image")
    up = st.file_uploader("Choose image",["jpg","png","jpeg"])

    if up:
        path = os.path.join(UPLOAD_FOLDER,up.name)
        with open(path,"wb") as f:
            f.write(up.getbuffer())
        st.image(path,300)

        if st.button("🚀 Detect"):
            st.session_state.image = path
            st.session_state.page="result"
            st.rerun()

    if st.button("⬅ Back"):
        st.session_state.page="home"; st.rerun()
# =================================================
# ================= VIDEO =========================
# =================================================
elif st.session_state.page == "video":
    set_bg(HOME_BG)
    st.title("🎥 Video Detection")

    vid = st.file_uploader("Upload Video", ["mp4", "avi", "mov"])

    if vid:
        path = os.path.join(UPLOAD_FOLDER, vid.name)
        with open(path, "wb") as f:
            f.write(vid.getbuffer())

        st.video(path)

        if st.button("🚀 Detect Video"):
            st.session_state.video = path
            st.session_state.page = "video_result"
            st.rerun()

    if st.button("⬅ Back"):
        st.session_state.page = "home"
        st.rerun()

# =================================================
# ================= RESULT ========================
# =================================================
elif st.session_state.page=="result":
    set_bg(HOME_BG)

    # ---- TOP RIGHT HORIZONTAL BUTTONS ----
    spacer, c1, c2, c3 = st.columns([6,6,6,4])

    img = st.session_state.image
    feat = extract_features(img)

    # ---- IMAGE PREDICTION (ENSEMBLE) ----
    if svm and rf:
       sp = svm.predict_proba(feat)[0]
       rp = rf.predict_proba(feat)[0]

       svm_prob = sp[1]
       rf_prob = rp[1]

    # Weighted Ensemble
       final_fake_prob = (0.5 * svm_prob) + (0.5 * rf_prob)

       conf = final_fake_prob
       res = "REAL" if final_fake_prob > 0.5 else "FAKE"
       model = "Ensemble (SVM + RF)"

    else:
      res, conf, model = "DEMO MODE", 1, "None"
    

    pdf = generate_pdf(img,res,model,conf)

    with c1:
        with open(pdf,"rb") as f:
            st.download_button("📄 Download PDF", f, "report.pdf")

    with c2:
        if st.button("🔁 Detect Another"):
            st.session_state.page="upload"
            st.rerun()

    with c3:
        if st.button("🏠 Home"):
            st.session_state.page="home"
            st.rerun()

    st.markdown("---")

    # ---- EXISTING CONTENT ----
    st.image(img,300)
    st.subheader("Forgery Heatmap Analysis")
    heat = generate_heatmap(img)
    st.image(heat, channels="BGR")

    st.success(f"Prediction: {res}")
    save_history("user", img, res, conf)
    st.info(f"Confidence: {conf*100:.2f}%")  
    st.progress(float(conf))

# =================================================
# ================= VIDEO RESULT ==================
# =================================================
elif st.session_state.page == "video_result":
    set_bg(HOME_BG)

    video = st.session_state.video
    st.video(video)

    feats = extract_video_features(video)

    if xgb_video and len(feats) > 0:
     probs = xgb_video.predict_proba(feats)[:, 1]
     conf = np.mean(probs)
     res = "REAL" if conf > 0.5 else "FAKE"
     model = "XGBoost (Video)"

     st.line_chart(probs)

    else:
      res, conf, model = "DEMO MODE", 1, "None"


    st.success(f"Prediction: {res}")
    st.info(f"Confidence: {conf*100:.2f}%")

    if st.button("🔁 Detect Another Video"):
        st.session_state.page = "video"
        st.rerun()

    if st.button("🏠 Home"):
        st.session_state.page = "home"
        st.rerun()
