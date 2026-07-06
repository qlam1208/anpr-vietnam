import streamlit as st
import pandas as pd
import os
from sqlalchemy import create_engine

st.set_page_config(page_title="Smart Parking Dashboard", layout="wide", initial_sidebar_state="collapsed")

# CSS Minimalist (Không bo góc cong vút, không loè loẹt)
st.markdown('''
<style>
    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        border-radius: 8px;
        padding: 20px;
        border: 1px solid rgba(255,255,255,0.1);
        text-align: center;
    }
    .metric-title {
        color: #94a3b8;
        font-size: 1.1rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 5px;
    }
    .metric-value {
        color: #e2e8f0;
        font-size: 2.2rem;
        font-weight: bold;
    }
    .metric-revenue {
        color: #10b981;
    }
</style>
''', unsafe_allow_html=True)

DATABASE_URL = "postgresql://admin:password@localhost:5432/smartparking"
engine = create_engine(DATABASE_URL)


@st.cache_data(ttl=5)
def load_data():
    query = "SELECT * FROM parking_sessions"
    df = pd.read_sql(query, engine)
    if not df.empty:
        df['entry_time'] = pd.to_datetime(df['entry_time'])
        df['exit_time'] = pd.to_datetime(df['exit_time'])
    return df


st.title("Smart Parking Control Center")
st.markdown("Dữ liệu Stream Real-time từ AI Computer Vision qua PostgreSQL.")

df = load_data()

if df.empty:
    st.warning("Hệ thống chưa ghi nhận dữ liệu.")
else:
    total_cars = len(df)
    cars_in = len(df[df['status'] == 'IN'])
    total_revenue = df['fee'].sum()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-title">Tổng Lượt Xe</div><div class="metric-value">{total_cars}</div></div>',
            unsafe_allow_html=True)
    with col2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-title">Xe Tồn Bãi</div><div class="metric-value">{cars_in}</div></div>',
            unsafe_allow_html=True)
    with col3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-title">Doanh Thu</div><div class="metric-value metric-revenue">{total_revenue:,.0f} VND</div></div>',
            unsafe_allow_html=True)

    st.markdown("---")

    # Chia Layout 2 cột: Biểu đồ và Luồng dữ liệu (Feed)
    col_chart, col_logs = st.columns([2, 1])

    with col_chart:
        st.subheader("Lưu lượng xe (Theo Giờ)")
        df['hour'] = df['entry_time'].dt.floor('h')
        hourly_traffic = df.groupby('hour').size().reset_index(name='Lượt xe')
        st.line_chart(hourly_traffic.set_index('hour'), color="#94a3b8")

    with col_logs:
        st.subheader("Biến động gần nhất")
        recent_df = df.sort_values(by='entry_time', ascending=False).head(5)

        for index, row in recent_df.iterrows():
            with st.container():
                c1, c2 = st.columns([1, 2])
                with c1:
                    img_path = f"data/correct_crops/{row['image_filename']}"
                    if os.path.exists(img_path):
                        st.image(img_path, width=120)
                    else:
                        st.markdown("*[Không có ảnh]*")
                with c2:
                    st.markdown(f"**{row['license_plate']}** [{row['status']}]")
                    st.caption(f"Vào: {row['entry_time'].strftime('%H:%M:%S')}")
                    if pd.notna(row['exit_time']):
                        st.caption(f"Ra: {row['exit_time'].strftime('%H:%M:%S')} | Phí: {row['fee']:,.0f}đ")
                st.markdown("---")