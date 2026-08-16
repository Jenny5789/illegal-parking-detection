"""
불법주정차 탐지 데모 - 멀티페이지 진입점

실행 방법 :

    conda activate parking
    streamlit run src/main.py

"""

import streamlit as st

from auth import is_logged_in

st.set_page_config(page_title="불법주정차 탐지 시스템", layout="wide", page_icon="🚗")

logged_in = is_logged_in()

pages = [st.Page("pages_app/dashboard.py", title="홈", icon="🏠")]

if logged_in:
    pages += [
        st.Page("pages_app/analyze.py", title="분석", icon="🔍"),
        st.Page("pages_app/logs.py", title="감지 로그", icon="📋"),
        st.Page("pages_app/roi_manage.py", title="ROI 관리", icon="⚙️"),
    ]
else:
    pages += [st.Page("pages_app/login.py", title="로그인", icon="🔑")]

pg = st.navigation(pages, position="top")
pg.run()