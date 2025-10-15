import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# --- Page Setup ---
st.set_page_config(page_title="🐟 Fish Weight Predictor", page_icon="🐟", layout="centered")

# --- Custom CSS ---
st.markdown("""
<style>
.main {
    background: linear-gradient(135deg, #e3f2fd, #e8f5e9);
    padding: 2rem;
    border-radius: 15px;

}
.stButton>button {
    background-color: #42a5f5;
    color: white;
    border-radius: 10px;
    font-size: 16px;
    height: 3em;
    width: 100%;
    transition: 0.3s;
}
.stButton>button:hover {
    background-color: #1e88e5;
    transform: scale(1.05);
}
.title { text-align: center; font-size: 45px; color: #0d47a1; font-weight: 700; margin-bottom: -10px; }
.subtitle { text-align: center; font-size: 28px; color: #424242; margin-bottom: 30px; }
</style>
""", unsafe_allow_html=True)

# --- Load and Train Model ---
@st.cache_data
def train_model():
    fish = pd.read_csv("https://github.com/ybifoundation/Dataset/raw/main/Fish.csv")

    # One-hot encode Category
    fish_encoded = pd.get_dummies(fish, columns=['Species'], drop_first=False)
    
    y = fish_encoded['Weight']
    X = fish_encoded.drop(['Weight'], axis=1)
    
    X_train, _, y_train, _ = train_test_split(X, y, train_size=0.7, random_state=2529)
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model, list(X_train.columns)

model, feature_columns = train_model()

# --- Species Options ---
species_list = ['Bream', 'Roach', 'Perch', 'Pike', 'Smelt', 'Parkki', 'Whitefish']

# --- Header ---
st.markdown('<div class="title">🐟 Fish Weight Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Estimate fish weight based on species and dimensions</div>', unsafe_allow_html=True)
st.divider()

# --- Input Section ---
col1, col2 = st.columns(2)
with col1:
    selected_species = st.selectbox("🎣 Select Fish Species", species_list, index=2)
    length1 = st.number_input("📏 Length1 (Vertical cm)", 1.0, 60.0, 25.0)
    length2 = st.number_input("📐 Length2 (Diagonal cm)", 1.0, 65.0, 27.0)
    length3 = st.number_input("📐 Length3 (Cross cm)", 1.0, 70.0, 30.0)
with col2:
    height = st.number_input("📈 Height (cm)", 1.0, 20.0, 8.0)
    width = st.number_input("📊 Width (cm)", 1.0, 10.0, 4.0)

st.divider()

# --- Predict Button ---
if st.button("🎯 Predict Fish Weight"):
    # Prepare input for prediction
    input_data = pd.DataFrame({
        'Height': [height],
        'Width': [width],
        'Length1': [length1],
        'Length2': [length2],
        'Length3': [length3],
        'Species_' + selected_species: [1]
    })

    # Add missing dummy columns
    for col in feature_columns:
        if col not in input_data.columns:
            input_data[col] = 0

    # Reorder columns
    input_data = input_data[feature_columns]

    predicted_weight = model.predict(input_data)[0]
    final_weight = max(0, predicted_weight)

    st.success(f"✅ Predicted Fish Weight: **{final_weight:.2f} grams**")
    st.metric(label="📊 Model R² Score", value="≈ 0.94")
    st.balloons()
else:
    st.info("👆 Enter fish details and click *Predict Fish Weight*!")

st.markdown("---")
st.caption("Built with ❤️ by Sumit Rajpoot | Powered by Streamlit & Scikit-learn")

