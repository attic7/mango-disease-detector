import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Mango Leaf Disease Detector", page_icon="🥭", layout="centered")

CLASS_NAMES = [
    "Anthracnose",
    "Bacterial Canker",
    "Cutting Weevil",
    "Die Back",
    "Gall Midge",
    "Healthy",
    "Powdery Mildew",
    "Sooty Mould",
]

DISEASE_REMEDIES = {
    "Anthracnose": {
        "cause": "Fungal infection (Colletotrichum gloeosporioides)",
        "symptoms": "Dark brown to black irregular spots on leaves, twigs, and blossoms that enlarge in humid weather.",
        "immediate_action": [
            "Prune and burn infected twigs, dead wood, and fallen leaves.",
            "Avoid overhead irrigation to reduce leaf wetness.",
        ],
        "treatment": [
            "Spray copper oxychloride (0.3%) on foliage at 15-day intervals.",
            "For blossom protection, spray carbendazim (0.1%) or thiophanate methyl (0.1%).",
        ],
        "prevention": "Maintain orchard sanitation before flowering and improve air circulation through pruning.",
    },
    "Bacterial Canker": {
        "cause": "Bacterial infection (Xanthomonas citri pv. mangiferaeindicae)",
        "symptoms": "Water-soaked lesions on leaves that turn dark brown/black with a yellow halo and raised cankers.",
        "immediate_action": [
            "Prune and destroy infected branches and fallen leaves.",
            "Disinfect pruning tools after each cut.",
        ],
        "treatment": [
            "Spray Streptocycline (0.01%) or Agrimycin-100 (0.01%) at 10-day intervals after first symptoms.",
            "Apply copper oxychloride (0.3%) sprays to limit bacterial spread.",
        ],
        "prevention": "Use disease-free planting material and avoid excess nitrogen or over-irrigation.",
    },
    "Cutting Weevil": {
        "cause": "Insect pest (Deporaus marginatus / leaf-cutting weevil)",
        "symptoms": "Clean, straight cuts across young tender leaves; severed leaf tips littering the ground.",
        "immediate_action": [
            "Collect and destroy cut, fallen leaves containing eggs/larvae under the tree.",
            "Plough/rake soil beneath the canopy to expose pupae to sunlight.",
        ],
        "treatment": [
            "Spray neem-based formulations (azadirachtin 1% @ 3 mL/L) on new tender flushes.",
            "For severe infestations, consult a local agricultural officer for targeted insecticide application.",
        ],
        "prevention": "Monitor new vegetative flushes closely and keep the orchard floor clean.",
    },
    "Die Back": {
        "cause": "Fungal infection (Lasiodiplodia theobromae)",
        "symptoms": "Drying and browning of twigs from the tip downward, with dark discoloration inside split twigs.",
        "immediate_action": [
            "Prune affected twigs at least 5-7 cm (2-3 inches) below the darkened/infected region and burn them.",
            "Apply Bordeaux paste or copper oxychloride paste to cut ends.",
        ],
        "treatment": [
            "Spray copper oxychloride (0.3%) or carbendazim (0.1%) at 15-20 day intervals.",
        ],
        "prevention": "Avoid water stress, protect trees from sunscald/wounds, and seal pruning cuts.",
    },
    "Gall Midge": {
        "cause": "Insect pest (Procontarinia matteiana / mango leaf gall midge)",
        "symptoms": "Small raised wart-like galls on leaf surfaces that later turn brown and leave shot-holes.",
        "immediate_action": [
            "Collect and burn heavily infested leaves and shoots.",
            "Hang yellow sticky traps to monitor and catch adult midges.",
        ],
        "treatment": [
            "Rake or plough soil under the canopy to expose pupae.",
            "Apply neem oil (3%) or azadirachtin on emerging flushes; avoid spraying during full bloom to protect pollinators.",
        ],
        "prevention": "Prune dense overlapping branches to allow sunlight penetration and reduce humidity.",
    },
    "Healthy": {
        "cause": "No disease or pest detected",
        "symptoms": "Vibrant green, intact leaves with no lesions, powdery coating, or galls.",
        "immediate_action": ["No treatment needed. Continue routine orchard care."],
        "treatment": ["Maintain balanced fertilization and proper irrigation."],
        "prevention": "Inspect new flushes regularly and keep the orchard floor free of fallen debris.",
    },
    "Powdery Mildew": {
        "cause": "Fungal infection (Oidium mangiferae)",
        "symptoms": "White, powdery fungal growth on young leaves, panicles, and flowers, causing premature drop.",
        "immediate_action": ["Act quickly at early panicle emergence or first white powdery patches."],
        "treatment": [
            "Spray wettable sulphur (0.2%, i.e., 2-3 g/L water) or carbendazim (0.1%) every 10-15 days.",
            "Do NOT apply sulphur when temperatures exceed 35 C to avoid leaf burn.",
        ],
        "prevention": "Prune crowded canopies for airflow and apply preventive spray before flowering if previously affected.",
    },
    "Sooty Mould": {
        "cause": "Saprophytic fungi (Capnodium / Meliola spp.) growing on insect honeydew",
        "symptoms": "Black velvety coating on upper leaf surfaces that blocks sunlight and reduces photosynthesis.",
        "immediate_action": [
            "Control sap-sucking insects (hoppers, mealybugs, scale insects) producing the honeydew.",
            "Prune and destroy heavily coated inner branches.",
        ],
        "treatment": [
            "Spray dilute starch solution (2-5% starch/maida) so the black mould flakes off as it dries.",
            "Manage sucking pests with neem-based sprays or recommended insecticides.",
        ],
        "prevention": "Control ants and sap-sucking pests early and maintain an open, well-lit canopy.",
    },
}


@st.cache_resource
def load_cnn_model():
    return tf.keras.models.load_model("mango_leaf_model.keras")


st.title("Mango Leaf Disease Detector & Remedy Guide")
st.write("Upload a mango leaf photo to identify the disease, confidence score, and management steps.")

model = load_cnn_model()
uploaded_file = st.file_uploader("Choose a mango leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Mango Leaf", use_container_width=True)

    img_resized = image.resize((224, 224))
    img_array = np.expand_dims(np.array(img_resized, dtype=np.float32), axis=0)

    preds = model.predict(img_array, verbose=0)
    pred_idx = int(np.argmax(preds[0]))
    confidence = float(preds[0][pred_idx]) * 100
    predicted_class = CLASS_NAMES[pred_idx]

    if predicted_class == "Healthy":
        st.success(f"**Prediction:** {predicted_class} ({confidence:.2f}% confidence)")
    else:
        st.warning(f"**Prediction:** {predicted_class} ({confidence:.2f}% confidence)")

    info = DISEASE_REMEDIES.get(predicted_class)
    if info:
        st.subheader("Management & Remedies")
        st.markdown(f"**Cause:** {info['cause']}")
        st.markdown(f"**Symptoms:** {info['symptoms']}")

        st.markdown("**Immediate Actions:**")
        for step in info["immediate_action"]:
            st.markdown(f"- {step}")

        st.markdown("**Recommended Treatment:**")
        for step in info["treatment"]:
            st.markdown(f"- {step}")

        st.markdown(f"**Prevention:** {info['prevention']}")