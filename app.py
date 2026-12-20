"""Aplikasi Streamlit: Klasifikasi Motif Batik Keraton (GLCM + LBP)."""
import cv2
import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

MODEL_PATH = "model_batik.pkl"

# --- Parameter ini HARUS sama persis dengan notebook (Sel 3A & 3B) ---
GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]


def extract_glcm(gray_img, distance=1):
    gray_q = (gray_img // 8).astype(np.uint8)
    glcm = graycomatrix(
        gray_q, distances=[distance], angles=ANGLES,
        levels=32, symmetric=True, normed=True,
    )
    feats = []
    for prop in GLCM_PROPS:
        feats.extend(graycoprops(glcm, prop).flatten())
    return np.array(feats)


def extract_lbp(gray_img, P=8, R=1):
    lbp = local_binary_pattern(gray_img, P=P, R=R, method="uniform")
    n_bins = P + 2
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_bins + 1), range=(0, n_bins))
    return hist.astype("float") / (hist.sum() + 1e-7)


def preprocess(file_bytes, img_size):
    """Decode -> BGR (sama seperti cv2.imread) -> grayscale -> resize."""
    arr = np.frombuffer(file_bytes, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None, None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, tuple(img_size))
    return bgr, resized


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Klasifikasi Batik Keraton", page_icon="🧵", layout="centered")
st.title("🧵 Klasifikasi Motif Batik Keraton")
st.caption("Ekstraksi fitur tekstur GLCM + LBP, dengan klasifikasi menggunakan model machine learning.")

try:
    bundle = load_model()
except FileNotFoundError:
    st.error(f"File `{MODEL_PATH}` tidak ditemukan. Letakkan di folder yang sama dengan `app.py`.")
    st.stop()

model = bundle["model"]
class_names = bundle["class_names"]
img_size = bundle.get("img_size", (64, 64))
trained_ver = bundle.get("sklearn_version")

if trained_ver and trained_ver != sklearn.__version__:
    st.warning(
        f"Model dilatih dengan scikit-learn {trained_ver}, sedangkan aplikasi memakai "
        f"{sklearn.__version__}. Samakan versi di `requirements.txt` agar hasil akurat."
    )

with st.sidebar:
    st.header("Tentang")
    st.write("**Kelas yang dikenali:**")
    for c in class_names:
        st.write(f"- {c}")
    st.write(f"**Pra-pemrosesan:** grayscale, {img_size[0]}×{img_size[1]} piksel")
    st.write("**Fitur:** GLCM (24) + LBP (10) = 34 fitur")

uploaded = st.file_uploader("Unggah foto motif batik", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    bgr, gray = preprocess(uploaded.getvalue(), img_size)
    if gray is None:
        st.error("Gambar tidak dapat dibaca. Coba file lain.")
        st.stop()

    col1, col2 = st.columns(2)
    col1.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), caption="Gambar asli", use_container_width=True)
    col2.image(gray, caption=f"Grayscale {img_size[0]}×{img_size[1]} (masukan model)", use_container_width=True)

    features = np.hstack([extract_glcm(gray, distance=1), extract_lbp(gray, P=8, R=1)]).reshape(1, -1)

    pred_idx = int(model.predict(features)[0])
    st.success(f"Prediksi motif: **{class_names[pred_idx]}**")

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features)[0]
        classes = list(model.classes_) if hasattr(model, "classes_") else list(range(len(class_names)))
        df = pd.DataFrame(
            {"Kelas": [class_names[int(c)] for c in classes], "Probabilitas": proba}
        ).sort_values("Probabilitas", ascending=False)
        st.subheader("Probabilitas tiap kelas")
        st.bar_chart(df.set_index("Kelas"))
        st.dataframe(df.assign(Probabilitas=(df["Probabilitas"] * 100).round(2).astype(str) + " %"),
                     hide_index=True, use_container_width=True)

    with st.expander("Lihat vektor fitur (34 nilai)"):
        names = [f"GLCM_{p}_{a}°" for p in GLCM_PROPS for a in (0, 45, 90, 135)] + \
                [f"LBP_bin{i}" for i in range(10)]
        st.dataframe(pd.DataFrame({"Fitur": names, "Nilai": features[0]}), hide_index=True)
else:
    st.info("Unggah gambar motif batik untuk memulai.")
