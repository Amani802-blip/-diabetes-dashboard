import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="Diabetes Analytics Dashboard",
    page_icon="🩺",
    layout="wide"
)

def check_password():
    st.title("🩺 Diabetes Analytics Dashboard")
    st.subheader("Healthcare Analytics — AUB OSB")
    pwd = st.text_input("Enter Password", type="password")
    if pwd == "diabetes2026":
        return True
    elif pwd:
        st.error("Wrong password. Try again.")
    return False

if not check_password():
    st.stop()

@st.cache_data
def load_data():
    df_global = pd.read_csv("diabetes_1.csv")
    df_patient = pd.read_csv("diabetes_2.csv")
    df_patient = df_patient[df_patient['smoking_history'] != 'No Info']
    return df_global, df_patient

df_global, df_patient = load_data()

st.sidebar.title("🩺 Navigation")
page = st.sidebar.radio("Go to", [
    "📊 Overview",
    "🌍 World Map",
    "👥 Patient Demographics",
    "📈 Risk Factors",
    "🤖 Diabetes Risk Predictor"
])

if page == "📊 Overview":
    st.title("📊 Diabetes Global Overview")
    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Patients", f"{len(df_patient):,}")
    col2.metric("Diabetic Rate", f"{df_patient['diabetes'].mean()*100:.1f}%")
    col3.metric("Avg Age (Diabetic)", f"{df_patient[df_patient['diabetes']==1]['age'].mean():.1f} yrs")
    col4.metric("Avg BMI (Diabetic)", f"{df_patient[df_patient['diabetes']==1]['bmi'].mean():.1f}")
    st.markdown("---")
    st.subheader("Global Diabetes Trend Over Time")
    df_trend = df_global[
        (df_global['metric_name'] == 'Percent') &
        (df_global['age_name'] == 'All ages')
    ].groupby('year')['val'].mean().reset_index()
    fig = px.line(df_trend, x='year', y='val',
                  markers=True,
                  title='Global Diabetes Prevalence (%) — 1990 to 2020',
                  labels={'val': 'Prevalence (%)', 'year': 'Year'})
    st.plotly_chart(fig, use_container_width=True)

elif page == "🌍 World Map":
    st.title("🌍 Global Diabetes Prevalence Map")
    st.markdown("---")
    year_selected = st.selectbox("Select Year", sorted(df_global['year'].unique()))
    df_map = df_global[
        (df_global['metric_name'] == 'Percent') &
        (df_global['age_name'] == 'All ages') &
        (df_global['year'] == year_selected)
    ]
    fig = px.choropleth(
        df_map,
        locations="location_name",
        locationmode="country names",
        color="val",
        hover_name="location_name",
        color_continuous_scale="Reds",
        title=f"Diabetes Prevalence (%) by Country — {year_selected}",
        labels={'val': 'Prevalence (%)'}
    )
    st.plotly_chart(fig, use_container_width=True)
    st.subheader(f"Top 10 Countries — {year_selected}")
    top10 = df_map.nlargest(10, 'val')[['location_name', 'val']]
    top10.columns = ['Country', 'Prevalence (%)']
    st.dataframe(top10, use_container_width=True)

elif page == "👥 Patient Demographics":
    st.title("👥 Patient Demographics Analysis")
    st.markdown("---")
    st.sidebar.markdown("### Filters")
    gender = st.sidebar.selectbox("Gender", ["All", "Female", "Male", "Other"])
    age_range = st.sidebar.slider("Age Range", 0, 80, (20, 60))
    df_f = df_patient.copy()
    if gender != "All":
        df_f = df_f[df_f['gender'] == gender]
    df_f = df_f[(df_f['age'] >= age_range[0]) & (df_f['age'] <= age_range[1])]
    col1, col2 = st.columns(2)
    with col1:
        fig1 = px.pie(df_f, names='gender', title='Gender Distribution')
        st.plotly_chart(fig1, use_container_width=True)
    with col2:
        fig2 = px.histogram(df_f, x='age', color='diabetes',
                            title='Age Distribution by Diabetes Status',
                            barmode='overlay')
        st.plotly_chart(fig2, use_container_width=True)
    smoking_df = df_f.groupby('smoking_history')['diabetes'].mean().reset_index()
    smoking_df.columns = ['Smoking History', 'Diabetes Rate']
    smoking_df['Diabetes Rate'] = smoking_df['Diabetes Rate'] * 100
    fig3 = px.bar(smoking_df, x='Smoking History', y='Diabetes Rate',
                  color='Diabetes Rate',
                  color_continuous_scale='Reds',
                  title='Diabetes Rate (%) by Smoking History')
    st.plotly_chart(fig3, use_container_width=True)
    race_cols = ['race:AfricanAmerican', 'race:Asian', 'race:Caucasian', 'race:Hispanic', 'race:Other']
    race_diabetes = {}
    for r in race_cols:
        rate = df_f[df_f[r] == 1]['diabetes'].mean() * 100
        race_diabetes[r.replace('race:', '')] = rate
    race_df = pd.DataFrame(list(race_diabetes.items()), columns=['Race', 'Diabetes Rate (%)'])
    fig4 = px.bar(race_df, x='Race', y='Diabetes Rate (%)',
                  color='Diabetes Rate (%)',
                  color_continuous_scale='Blues',
                  title='Diabetes Rate (%) by Race')
    st.plotly_chart(fig4, use_container_width=True)

elif page == "📈 Risk Factors":
    st.title("📈 Diabetes Risk Factors Analysis")
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        fig1 = px.box(df_patient, x='diabetes', y='bmi',
                      color='diabetes',
                      title='BMI: Diabetic vs Non-Diabetic')
        st.plotly_chart(fig1, use_container_width=True)
    with col2:
        fig2 = px.box(df_patient, x='diabetes', y='hbA1c_level',
                      color='diabetes',
                      title='HbA1c Level: Diabetic vs Non-Diabetic')
        st.plotly_chart(fig2, use_container_width=True)
    col3, col4 = st.columns(2)
    with col3:
        fig3 = px.histogram(df_patient, x='blood_glucose_level',
                            color='diabetes',
                            barmode='overlay',
                            title='Blood Glucose Level Distribution')
        st.plotly_chart(fig3, use_container_width=True)
    with col4:
        hyp = df_patient.groupby('hypertension')['diabetes'].mean().reset_index()
        hyp['hypertension'] = hyp['hypertension'].map({0: 'No', 1: 'Yes'})
        fig4 = px.bar(hyp, x='hypertension', y='diabetes',
                      color='hypertension',
                      title='Diabetes Rate by Hypertension')
        st.plotly_chart(fig4, use_container_width=True)
    st.subheader("Diabetes Prevalence by Age Group (Global)")
    df_age = df_global[
        (df_global['metric_name'] == 'Percent') &
        (df_global['year'] == 2020) &
        (df_global['age_name'] != 'All ages')
    ].groupby('age_name')['val'].mean().reset_index()
    fig5 = px.bar(df_age, x='age_name', y='val',
                  title='Diabetes Prevalence (%) by Age Group — 2020',
                  labels={'val': 'Prevalence (%)', 'age_name': 'Age Group'},
                  color='val',
                  color_continuous_scale='Reds')
    st.plotly_chart(fig5, use_container_width=True)

elif page == "🤖 Diabetes Risk Predictor":
    st.title("🤖 Diabetes Risk Predictor")
    st.markdown("---")
    @st.cache_resource
    def train_model():
        features = ['age', 'bmi', 'hbA1c_level', 'blood_glucose_level', 'hypertension', 'heart_disease']
        X = df_patient[features]
        y = df_patient['diabetes']
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        model = LogisticRegression()
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        return model, scaler, acc
    model, scaler, acc = train_model()
    st.success(f"✅ Model Accuracy: {acc*100:.1f}%")
    st.markdown("---")
    st.subheader("Enter Patient Information")
    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Age", 1, 80, 30)
        bmi = st.slider("BMI", 10.0, 60.0, 25.0)
        hba1c = st.slider("HbA1c Level", 3.0, 9.0, 5.0)
    with col2:
        glucose = st.slider("Blood Glucose Level", 80, 300, 120)
        hypertension = st.selectbox("Has Hypertension?", [0, 1], format_func=lambda x: "Yes" if x else "No")
        heart_disease = st.selectbox("Has Heart Disease?", [0, 1], format_func=lambda x: "Yes" if x else "No")
    if st.button("🔍 Predict Diabetes Risk", use_container_width=True):
        input_data = scaler.transform([[age, bmi, hba1c, glucose, hypertension, heart_disease]])
        prob = model.predict_proba(input_data)[0][1]
        st.markdown("---")
        if prob >= 0.7:
            st.error(f"🔴 HIGH RISK — {prob*100:.1f}% probability of diabetes")
            st.warning("Recommend: Immediate clinical consultation")
        elif prob >= 0.4:
            st.warning(f"🟡 MODERATE RISK — {prob*100:.1f}% probability of diabetes")
            st.info("Recommend: Lifestyle changes and monitoring")
        else:
            st.success(f"🟢 LOW RISK — {prob*100:.1f}% probability of diabetes")
            st.info("Recommend: Maintain healthy lifestyle")
