import streamlit as st
import joblib
import pandas as pd
import json
from html import escape
import urllib.parse
import os
import base64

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

st.title("🩺 AI-Based Disease Risk Prediction")
# Disclaimer moved to the end of the questionnaire (shown centered and as footer)


# CSS for font & button styling
st.markdown("""
<style>
.question-text {
    font-size: 28px !important;
    font-weight: 600;
    margin-bottom: 20px;
}
div[role="radiogroup"] label {
    font-size: 20px !important;
}
.stButton > button {
    height: 48px !important;
    width: 100% !important;
    font-size: 18px !important;
    white-space: nowrap !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 8px !important;
}

.disclaimer-fixed {
    position: fixed;
    bottom: 24px;
    left: 50%;
    transform: translateX(-50%);
    /* transparent background so it blends with page */
    background: transparent !important;
    /* white font for the disclaimer */
    color: #ffffff !important;
    /* subtle shadow for legibility on light backgrounds */
    text-shadow: 0 1px 2px rgba(0,0,0,0.6);
    padding: 10px 14px;
    /* remove rounded white box and shadow */
    border-radius: 0;
    box-shadow: none;
    font-size: 14px;
    z-index: 2147483647 !important;
    display: flex;
    align-items: center;
    gap: 12px;
    max-width: 90%;
}
.disclaimer-fixed button {
    background: transparent;
    border: none;
    color: #ffffff !important;
    font-size: 18px;
    line-height: 1;
    cursor: pointer;
}
</style>
""", unsafe_allow_html=True)

# Persistent disclaimer shown on every page (bottom-middle; dismissible for current session only)
st.markdown("""
<div class='disclaimer-fixed' id='disclaimer-fixed' role='region' aria-label='Disclaimer' style='display:flex'>
  <div style='flex:1; text-align:center;'>⚠️ <strong>This is not a medical diagnosis.</strong> Please consult a doctor.</div>
  <button id='dismiss-disclaimer' aria-label='Dismiss disclaimer' title='Dismiss'>✕</button>
</div>
<script>
(function(){
  // Dismiss is session-only (no localStorage) so the disclaimer always appears in the bottom middle on page load
  function updateVisibility(){
    try{
      const el = document.getElementById('disclaimer-fixed'); if (!el) return;
      el.style.display = 'flex';
    }catch(e){ console.log(e); }
  }
  document.addEventListener('click', function(e){
    if (e.target && e.target.id === 'dismiss-disclaimer'){
      const el = document.getElementById('disclaimer-fixed'); if (el) el.style.display = 'none';
    }
  });
  // Ensure it is visible after Streamlit renders
  setTimeout(updateVisibility, 200);
  setTimeout(updateVisibility, 1000);
})();
</script>
""", unsafe_allow_html=True) 


total_steps = len(FEATURES)
# Only show question UI if step < total_steps

if st.session_state.step < total_steps:
    current_feature = FEATURES[st.session_state.step]
    question_text, options = questions[current_feature]
    st.progress((st.session_state.step + 1) / total_steps)
    st.markdown(f"### Question {st.session_state.step + 1} of {total_steps}")
    st.markdown(f"<div class='question-text'>{question_text}</div>", unsafe_allow_html=True)

    # Read-aloud toggle (speaks the question using the browser's SpeechSynthesis API)
    # Default and fixed voice: Google UK English Female
    voice_option = "Google UK English Female"
    read_aloud = st.checkbox("🔊 Read question aloud", value=True, key="read_aloud")

    if read_aloud:
        # Use json.dumps to safely embed the question into JS (avoids cross-iframe DOM access issues)
        js_text = json.dumps(question_text)
        js_voice_choice = json.dumps(voice_option)
        st.components.v1.html(f"""<script>
        (function() {{
            const text = {js_text};
            if (!text) return;

            function chooseVoice(voices) {{
                // Prefer explicit Google UK female voice, fallback to first English voice
                let preferred = voices.find(v => /google uk english female/i.test(v.name));
                if (!preferred) preferred = voices.find(v => v.lang && v.lang.startsWith('en')) || voices[0];
                return preferred;
            }}

            function speakOnce() {{
                try {{
                    if (!window.speechSynthesis) return false;
                    window.speechSynthesis.cancel();
                    const utter = new SpeechSynthesisUtterance(text);
                    // prefer British English for Google UK voice
                    utter.lang = 'en-GB';
                    utter.rate = 1;
                    utter.pitch = 1.1;
                    utter.volume = 1;

                    const voices = window.speechSynthesis.getVoices() || [];
                    const preferred = chooseVoice(voices);
                    if (preferred) utter.voice = preferred;

                    utter.onstart = function() {{
                        const btn = document.getElementById('enable-speech-btn');
                        if (btn) btn.remove();
                    }};

                window.speechSynthesis.speak(utter);
                return true;
            }} catch (e) {{ console.log('Speech synthesis error', e); return false; }}
        }}

        function createEnableButton() {{
            if (document.getElementById('enable-speech-btn')) return;
            const btn = document.createElement('button');
            btn.id = 'enable-speech-btn';
            btn.innerText = 'Enable audio';
            Object.assign(btn.style, {{
                position: 'fixed',
                bottom: '16px',
                right: '16px',
                zIndex: 999999,
                padding: '8px 12px',
                background: '#007bff',
                color: '#fff',
                border: 'none',
                borderRadius: '6px',
                cursor: 'pointer',
                boxShadow: '0 2px 6px rgba(0,0,0,0.2)'
            }});
            btn.addEventListener('click', function() {{ speakOnce(); btn.remove(); }});
            document.body.appendChild(btn);
        }}

        // Try to speak repeatedly until succeeds or timeout
        let attempts = 0;
        const maxAttempts = 10;
        function trySpeak() {{
            const ok = speakOnce();
            attempts++;
            setTimeout(function() {{
                if (window.speechSynthesis.speaking) {{
                    // spoken
                    const btn = document.getElementById('enable-speech-btn'); if (btn) btn.remove();
                }} else {{
                    if (attempts < maxAttempts) {{
                        // wait a bit and try again; voices might not be loaded yet
                        if (!window.speechSynthesis.getVoices().length) {{
                            window.speechSynthesis.addEventListener('voiceschanged', function() {{ if (!window.speechSynthesis.speaking) speakOnce(); }});
                        }}
                        setTimeout(trySpeak, 300);
                    }} else {{
                        createEnableButton();
                    }}
                }}
            }}, 300);
        }}

        if (document.readyState === 'complete' || document.readyState === 'interactive') {{ trySpeak(); }} else {{ window.addEventListener('DOMContentLoaded', trySpeak); }}
    }})();
    </script>""", height=0)

# Image selection UI (click the image to select the option)
st.markdown("""
<style>
.image-option {display:flex; flex-direction:column; align-items:center; gap:6px;}
.image-option img {width:140px; height:140px; object-fit:cover; border-radius:12px; border:2px solid transparent; cursor:pointer;}
.image-option.selected img {border-color:#2E86AB; box-shadow:0 4px 10px rgba(46,134,171,0.2);}
.image-option .label {font-size:16px; font-weight:600; margin-top:6px; text-align:center}
</style>
""", unsafe_allow_html=True)

# Build image data URIs from files in the local images folder so they always load in the browser
def data_uri_for_image(filename):
    img_path = os.path.join(os.path.dirname(__file__), "images", filename)
    if not os.path.exists(img_path):
        return ""
    with open(img_path, "rb") as f:
        raw = f.read()
    ext = os.path.splitext(filename)[1].lower().lstrip('.')
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"

option_to_file = {
    "Never": "never.jpeg",
    "Sometimes": "sometimes.jpeg",
    "Often": "often.jpeg",
    "Very energetic": "very_energetic.jpeg",
    "Normal": "normal.jpeg",
    "Very tired": "very_tired.jpeg",
    "Slightly difficult": "slightly_difficult.jpeg",
    "Very difficult": "very_difficult.jpeg",
    "I don’t smoke": "don't_smoke.jpeg",
    "Occasionally": "occasionally.jpeg",
    "Daily": "daily.jpeg",
    "Once in a while": "once_in_while.jpeg",
    "Frequently": "frequently.jpeg",
    "No": "never.jpeg",
    "Once": "once_in_while.jpeg",
    "Many times": "frequently.jpeg",
    "No history": "never.jpeg",
    "One parent": "once_in_while.jpeg",
    "Both parents": "frequently.jpeg",
    "Very active": "very_energetic.jpeg",
    "Moderately active": "normal.jpeg",
    "Mostly inactive": "very_tired.jpeg",
    "Balanced": "normal.jpeg",
    "Mixed": "occasionally.jpeg",
    "Mostly junk food": "often.jpeg",
    "1–2 times": "once_in_while.jpeg",
    "More than 3 times": "frequently.jpeg",
    "Rarely": "occasionally.jpeg",
    "Dry": "normal.jpeg",
    "Very dry": "very_difficult.jpeg",
    "A little": "once_in_while.jpeg",
    "A lot": "often.jpeg"
}

image_map = {}
# Precompute URIs (fallback to normal.jpeg if missing)
for opt, fname in option_to_file.items():
    uri = data_uri_for_image(fname)
    if not uri:
        uri = data_uri_for_image('normal.jpeg') or ''
    image_map[opt] = uri



# Use only session state and widgets for selection
# Remove all query param logic for compatibility

if st.session_state.step < total_steps:
    cols = st.columns(len(options))
    st.markdown("""
    <style>
    .stButton > button.opt-btn {
        min-width: 40px !important;
        max-width: 70px !important;
        width: 60px !important;
        padding-left: 0.2em !important;
        padding-right: 0.2em !important;
        font-size: 14px !important;
        margin: 0 auto !important;
    display: block !important;
}
</style>
""", unsafe_allow_html=True)
    for i, opt in enumerate(options):
        col = cols[i]
        img_src = image_map.get(opt, "images/normal.jpeg")
        is_selected = (st.session_state.answers.get(current_feature) == opt)
        selected_class = "selected" if is_selected else ""
        # Show image first
        col.markdown(f"""<div class='image-option {selected_class}' id='opt-{i}'>
            <img src="{img_src}" alt="{escape(opt)}">
            </div>""", unsafe_allow_html=True)
        # Add vertical gap between image and button
        col.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
        # Button below image, no text label above, with custom class
        button_clicked = col.button(opt, key=f"opt_{current_feature}_{i}")
        # Add custom class to button for width styling
        col.markdown(f"""
        <script>
        var btns = window.parent.document.querySelectorAll('button[data-testid=\"stButton\"]');
        if (btns && btns.length > {i}) {{
            btns[{i}].classList.add('opt-btn');
        }}
        </script>
        """, unsafe_allow_html=True)
    if button_clicked:
        st.session_state.answers[current_feature] = opt
        st.rerun()

# Buttons at edges (same style)
col1, col2, col3 = st.columns([1,6,1])

with col1:
    if st.button("←\u00A0Back") and st.session_state.step > 0:
        st.session_state.step -= 1
        st.rerun()


with col3:
    if st.session_state.step < total_steps - 1:
        if st.button("Next →"):
            st.session_state.step += 1
            st.rerun()
    elif st.session_state.step == total_steps - 1:
        if st.button("Next →", key="to_pie_chart"):
            st.session_state.step += 1
            st.rerun()

if st.session_state.step == total_steps:
    st.markdown("## 📊 Disease Risk (Pie Chart)")
    values = [encode(st.session_state.answers.get(f, "Never")) for f in FEATURES]
    user_df = pd.DataFrame([values], columns=FEATURES)
    results = {
        "Diabetes": diabetes_model.predict_proba(user_df)[0][1] * 100,
        "Hypertension": hypertension_model.predict_proba(user_df)[0][1] * 100,
        "Asthma": asthma_model.predict_proba(user_df)[0][1] * 100,
        "Chronic Kidney Disease": ckd_model.predict_proba(user_df)[0][1] * 100,
        "Thyroid Disorder": thyroid_model.predict_proba(user_df)[0][1] * 100
    }
    import matplotlib.pyplot as plt
    import datetime
    import tempfile
    color_map = ["#d62728", "#ffcc00", "#2ca02c", "#1f77b4", "#ff7f0e"]
    fig, ax = plt.subplots()
    wedges, texts, autotexts = ax.pie(results.values(), labels=None, autopct='%1.0f%%', startangle=90, colors=color_map)
    ax.axis('equal')
    ax.legend(wedges, results.keys(), title="Diseases", loc="center left", bbox_to_anchor=(1, 0.5))
    st.pyplot(fig)
    # Save pie chart to a temporary file for PDF
    tmp_img = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
    fig.savefig(tmp_img.name, bbox_inches='tight')
    tmp_img.close()

    # Risk level mapping
    def risk_level(val):
        if val >= 60:
            return "High", "🔴"
        elif val >= 30:
            return "Medium", "🟡"
        else:
            return "Low", "🟢"

    # Show risk values with color and level
    disease_display = [
        ("Diabetes", results["Diabetes"]),
        ("Hypertension", results["Hypertension"]),
        ("Asthma", results["Asthma"]),
        ("Chronic Kidney Disease", results["Chronic Kidney Disease"]),
        ("Thyroid Disorder", results["Thyroid Disorder"])
    ]

    # --- Custom CSS for font sizes ---
    st.markdown("""
    <style>
    .big-text { font-size: 1.2em !important; }
    .main-reason { font-size: 1.15em !important; margin-bottom: 0.3em; }
    .risk-header { font-size: 1.5em !important; font-weight: bold; }
    .precaution-text { font-size: 1.05em !important; }
    .learnmore-text { font-size: 1.05em !important; }
    </style>
    """, unsafe_allow_html=True)

    # Risk display with larger font
    for disease, risk in disease_display:
        level, emoji = risk_level(risk)
        st.markdown(f"<span class='big-text'>{emoji} <b>{disease}</b> – {risk:.0f}% ({level})</span>", unsafe_allow_html=True)

    # Highest risk disease
    highest = max(results.items(), key=lambda x: x[1])
    high_name, high_val = highest
    high_level, high_emoji = risk_level(high_val)
    st.markdown(f"<div class='risk-header'>⚠️ Highest Risk Disease</div>\n<span class='big-text'>{high_name} – {high_val:.0f}% ({high_level}) {high_emoji}</span>", unsafe_allow_html=True)

    # Main reasons (example logic, you can expand)
    main_reasons = []
    if high_name == "Diabetes":
        if st.session_state.answers.get("night_urination") == "More than 3 times":
            main_reasons.append("Frequent urination")
        if st.session_state.answers.get("family_diabetes") in ["One parent", "Both parents"]:
            main_reasons.append("Family history of diabetes")
        if st.session_state.answers.get("weight_change_new") == "A lot":
            main_reasons.append("High BMI (overweight)")
        if st.session_state.answers.get("activity") == "Mostly inactive":
            main_reasons.append("Low physical activity")
    elif high_name == "Hypertension":
        if st.session_state.answers.get("bp_history") == "Many times":
            main_reasons.append("History of high blood pressure")
        if st.session_state.answers.get("diet") == "Mostly junk food":
            main_reasons.append("Unhealthy diet")
        if st.session_state.answers.get("activity") == "Mostly inactive":
            main_reasons.append("Low physical activity")
    elif high_name == "Asthma":
        if st.session_state.answers.get("breathing") == "Very difficult":
            main_reasons.append("Severe breathing difficulty")
        if st.session_state.answers.get("smoking") == "Daily":
            main_reasons.append("Smoking habit")
    elif high_name == "Chronic Kidney Disease":
        if st.session_state.answers.get("swelling_new") == "Often":
            main_reasons.append("Frequent swelling in feet/ankles")
        if st.session_state.answers.get("night_urination") == "More than 3 times":
            main_reasons.append("Frequent urination at night")
    elif high_name == "Thyroid Disorder":
        if st.session_state.answers.get("skin") == "Very dry":
            main_reasons.append("Very dry skin")
        if st.session_state.answers.get("weight_change_new") == "A lot":
            main_reasons.append("Sudden weight change")

    # Always show Main Reasons if any
    if main_reasons:
        st.markdown("<div class='big-text'>📌 <b>Main Reasons</b></div>", unsafe_allow_html=True)
        for reason in main_reasons:
            st.markdown(f"<div class='main-reason'>✔ {reason}</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='big-text'>📌 <b>Main Reasons</b></div>", unsafe_allow_html=True)
        st.markdown("<div class='main-reason'>No specific main reasons detected based on your answers.</div>", unsafe_allow_html=True)

    # General precautions (smaller font)
    st.markdown("""
    <div class='precaution-text'>💡 <b>General Precautions</b></div>
    <div class='precaution-text'>🥗 Eat a healthy diet</div>
    <div class='precaution-text'>🏃 Exercise at least 30 minutes daily</div>
    <div class='precaution-text'>🧪 Get blood sugar tested regularly</div>
    <div class='precaution-text'>🚭 Avoid smoking and alcohol</div>
    """, unsafe_allow_html=True)

    # Learn more (trusted sources, smaller font)
    st.markdown("<div class='learnmore-text'>🎥 <b>Learn More (Trusted Sources)</b></div>", unsafe_allow_html=True)
    if high_name == "Diabetes":
        st.markdown("""
        <div class='learnmore-text'><a href="https://www.youtube.com/watch?v=2J3I4_hU8Ns" target="_blank">WHO – Diabetes Prevention (YouTube)</a></div>
        <div class='learnmore-text'><a href="https://www.cdc.gov/diabetes/basics/prediabetes.html" target="_blank">CDC – Prediabetes & Diabetes</a></div>
        <div class='learnmore-text'><a href="https://www.niddk.nih.gov/health-information/diabetes/overview/what-is-diabetes" target="_blank">NIH – What is Diabetes?</a></div>
        """, unsafe_allow_html=True)
    elif high_name == "Hypertension":
        st.markdown("""
        <div class='learnmore-text'><a href="https://www.youtube.com/watch?v=6Uu2bYbQqv4" target="_blank">WHO – Hypertension (YouTube)</a></div>
        <div class='learnmore-text'><a href="https://www.cdc.gov/bloodpressure/about.htm" target="_blank">CDC – High Blood Pressure</a></div>
        <div class='learnmore-text'><a href="https://www.heart.org/en/health-topics/high-blood-pressure" target="_blank">AHA – High Blood Pressure</a></div>
        """, unsafe_allow_html=True)
    elif high_name == "Asthma":
        st.markdown("""
        <div class='learnmore-text'><a href="https://www.youtube.com/watch?v=Q6oH1j6hQhA" target="_blank">WHO – Asthma (YouTube)</a></div>
        <div class='learnmore-text'><a href="https://www.cdc.gov/asthma/default.htm" target="_blank">CDC – Asthma</a></div>
        <div class='learnmore-text'><a href="https://www.lung.org/lung-health-diseases/lung-disease-lookup/asthma" target="_blank">American Lung Association – Asthma</a></div>
        """, unsafe_allow_html=True)
    elif high_name == "Chronic Kidney Disease":
        st.markdown("""
        <div class='learnmore-text'><a href="https://www.youtube.com/watch?v=Qw5L5tGvQwE" target="_blank">WHO – Kidney Health (YouTube)</a></div>
        <div class='learnmore-text'><a href="https://www.cdc.gov/kidneydisease/basics.html" target="_blank">CDC – Chronic Kidney Disease</a></div>
        <div class='learnmore-text'><a href="https://www.kidney.org/atoz/content/about-chronic-kidney-disease" target="_blank">National Kidney Foundation – CKD</a></div>
        """, unsafe_allow_html=True)
    elif high_name == "Thyroid Disorder":
        st.markdown("""
        <div class='learnmore-text'><a href="https://www.youtube.com/watch?v=6qkqKk6hQ9A" target="_blank">Thyroid Disease – Mayo Clinic (YouTube)</a></div>
        <div class='learnmore-text'><a href="https://www.thyroid.org/thyroid-information/" target="_blank">American Thyroid Association</a></div>
        <div class='learnmore-text'><a href="https://www.niddk.nih.gov/health-information/endocrine-diseases/thyroid-disease" target="_blank">NIH – Thyroid Disease</a></div>
        """, unsafe_allow_html=True)

    # Nearby hospitals (example)
    st.markdown("""
🏥 **Nearby Hospitals**

• Government Medical College Hospital  
• Apollo Hospital  
• City General Hospital
    """)

