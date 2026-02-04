import streamlit as st
import joblib
import pandas as pd

# Load models
diabetes_model = joblib.load("Diabetes_model.pkl")
asthma_model = joblib.load("Asthma_model.pkl")
hypertension_model = joblib.load("Hypertension_model.pkl")
ckd_model = joblib.load("CKD_model.pkl")
thyroid_model = joblib.load("Thyroid_model.pkl")

FEATURES = [
    "thirst","energy","breathing","smoking","alcohol",
    "bp_history","family_diabetes","activity","diet",
    "swelling_new","night_urination","chest_tightness",
    "skin","weight_change_new","dizziness"
]

questions = {
    "thirst": ("How often do you feel unusually thirsty?", ["Never","Sometimes","Often"]),
    "energy": ("By afternoon, how energetic do you usually feel?", ["Very energetic","Normal","Very tired"]),
    "breathing": ("How would you describe your breathing most days?", ["Normal","Slightly difficult","Very difficult"]),
    "smoking": ("Which best describes your smoking habit?", ["I don’t smoke","Occasionally","Daily"]),
    "alcohol": ("How often do you drink alcohol?", ["Never","Once in a while","Frequently"]),
    "bp_history": ("Have you ever been told your blood pressure is high?", ["No","Once","Many times"]),
    "family_diabetes": ("Does diabetes run in your family?", ["No history","One parent","Both parents"]),
    "activity": ("How active is your daily routine?", ["Very active","Moderately active","Mostly inactive"]),
    "diet": ("How would you describe your diet?", ["Balanced","Mixed","Mostly junk food"]),
    "swelling_new": ("Do you notice swelling in your feet or ankles?", ["Never","Sometimes","Often"]),
    "night_urination": ("How often do you need to urinate at night?", ["Never","1–2 times","More than 3 times"]),
    "chest_tightness": ("Do you experience chest tightness?", ["Never","Rarely","Frequently"]),
    "skin": ("How is your skin condition lately?", ["Normal","Dry","Very dry"]),
    "weight_change_new": ("Have you noticed sudden weight changes recently?", ["No","A little","A lot"]),
    "dizziness": ("How often do you feel dizzy or lightheaded?", ["Never","Sometimes","Often"])
}

def encode(ans):
    mapping = {
        "Never": 0, "Sometimes": 1, "Often": 2,
        "Very energetic": 0, "Normal": 1, "Very tired": 2,
        "Normal": 0, "Slightly difficult": 1, "Very difficult": 2,
        "I don’t smoke": 0, "Occasionally": 1, "Daily": 2,
        "Once in a while": 1, "Frequently": 2,
        "No": 0, "Once": 1, "Many times": 2,
        "No history": 0, "One parent": 1, "Both parents": 2,
        "Very active": 0, "Moderately active": 1, "Mostly inactive": 2,
        "Balanced": 0, "Mixed": 1, "Mostly junk food": 2,
        "1–2 times": 1, "More than 3 times": 2,
        "Rarely": 1, "Dry": 1,
        "Frequently": 2, "Very dry": 2,
        "A little": 1, "A lot": 2
    }
    return mapping.get(ans, 0)

if "step" not in st.session_state:
    st.session_state.step = 0
if "answers" not in st.session_state:
    st.session_state.answers = {}

st.title("🩺 Health Risk Questionnaire")

total_steps = len(FEATURES)
current_feature = FEATURES[st.session_state.step]
question_text, options = questions[current_feature]

st.progress((st.session_state.step + 1) / total_steps)
st.subheader(f"Question {st.session_state.step + 1} of {total_steps}")
st.write(question_text)


# Display an image (replace 'your_image_path.jpg' with the actual image if needed)
st.image('images/normal.jpeg', use_column_width=True)

# Center the buttons below the image and highlight selected in red
selected = st.session_state.answers.get(current_feature, None)
button_html = "<div style='display: flex; justify-content: center; gap: 24px; margin-top: 20px;'>"
for opt in options:
    is_selected = (selected == opt)
    color = '#fff' if not is_selected else '#fff'
    bg = '#d9534f' if is_selected else '#f0f2f6'
    border = '2px solid #d9534f' if is_selected else '1px solid #ccc'
    button_html += f"""
    <form action="" method="post" style="margin:0; padding:0; display:inline;">
        <button name="opt" value="{opt}" type="submit" style="padding: 12px 28px; font-size: 18px; border-radius: 8px; background: {bg}; color: {color}; border: {border}; cursor:pointer; outline:none; min-width:100px;">{opt}</button>
    </form>
    """
button_html += "</div>"

clicked = st.experimental_get_query_params().get('opt', [None])[0]
if clicked in options:
    st.session_state.answers[current_feature] = clicked
    st.experimental_set_query_params()
    st.rerun()

st.markdown(button_html, unsafe_allow_html=True)

col1, col2, col3 = st.columns([1,6,1])
with col1:
    if st.button("← Back") and st.session_state.step > 0:
        st.session_state.step -= 1
        st.rerun()

with col3:
    if st.button("Next →") and st.session_state.step < total_steps - 1:
        st.session_state.step += 1
        st.rerun()

if st.session_state.step == total_steps - 1:
    st.markdown("## ✅ Ready to Predict")

    if st.button("Predict Risk"):
        values = [encode(st.session_state.answers[f]) for f in FEATURES]
        user_df = pd.DataFrame([values], columns=FEATURES)

        results = {
            "Diabetes": diabetes_model.predict_proba(user_df)[0][1] * 100,
            "Asthma": asthma_model.predict_proba(user_df)[0][1] * 100,
            "Hypertension": hypertension_model.predict_proba(user_df)[0][1] * 100,
            "Chronic Kidney Disease": ckd_model.predict_proba(user_df)[0][1] * 100,
            "Thyroid Disorder": thyroid_model.predict_proba(user_df)[0][1] * 100
        }

        st.subheader("📊 Predicted Risk Levels:")
        for disease, risk in results.items():
            st.write(f"**{disease}**: {risk:.2f}%")
