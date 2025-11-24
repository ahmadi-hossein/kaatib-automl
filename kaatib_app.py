import streamlit as st
import pandas as pd
import pickle
import os

# لود مدل
if not os.path.exists('kaatib_best_model.pkl'):
    st.error("مدل پیدا نشد! اول مدل رو آموزش بده")
else:
    with open('kaatib_best_model.pkl', 'rb') as f:
        model = pickle.load(f)

st.set_page_config(page_title="کاتب - پیش‌بینی قیمت خانه", page_icon="🏠", layout="centered")

st.markdown("""
<style>
    .big-title {font-size: 50px !important; text-align: center; color: #1E90FF;}
    .header {font-size: 24px; text-align: center; color: #333;}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="big-title">کاتب 🏠</h1>', unsafe_allow_html=True)
st.markdown('<p class="header">اولین AutoML تمام‌فارسی - پیش‌بینی قیمت خانه تهران</p>', unsafe_allow_html=True)
st.write("---")

st.write("**فقط یه فایل CSV آپلود کن (حتی یه سطر!) کاتب قیمتش رو می‌گه!**")

uploaded_file = st.file_uploader("آپلود CSV (ستون‌ها: Area, Room, Parking, Warehouse, Elevator, Address)", type=['csv'])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    original_df = df.copy()
    
    # پیش‌پردازش دقیقاً مثل آموزش
    df['Area'] = pd.to_numeric(df['Area'].astype(str).str.replace(',', ''), errors='coerce')
    df['Area'] = df['Area'].fillna(df['Area'].median() if not df['Area'].isna().all() else 100)

    for col in ['Parking', 'Warehouse', 'Elevator']:
        df[col] = df[col].astype(str).str.lower().map({'true':1, 'false':0, 'yes':1, 'no':0, '1':1, '0':0}).fillna(0).astype(int)

    df['Address'] = df['Address'].fillna('نامشخص').astype(str)

    features = df.drop(columns=['Price', 'Price(USD)'], errors='ignore')

    with st.spinner('کاتب داره فکر می‌کنه...'):
        pred = model.predict(features)
        df['پیش‌بینی کاتب (تومان)'] = (pred).astype('int64')

    st.success("✅ پیش‌بینی انجام شد!")
    st.balloons()

    result = original_df.copy()
    result['پیش‌بینی کاتب (تومان)'] = df['پیش‌بینی کاتب (تومان)'].astype('int64')

    st.dataframe(result.style.format({"پیش‌بینی کاتب (تومان)": "{:,.0f}"}))

    csv = result.to_csv(index=False).encode('utf-8-sig')
    st.download_button(
        "📥 دانلود نتایج با پیش‌بینی کاتب",
        csv,
        "پیش‌بینی_کاتب.csv",
        "text/csv",
        key='download-csv'
    )
