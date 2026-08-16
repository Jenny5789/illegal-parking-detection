"""
[로그아웃] 탭 목록의 마지막 항목. 클릭해서 이 페이지에 들어오는 즉시 로그아웃 처리하고 홈으로 이동.
"""

import streamlit as st

st.session_state["logged_in"] = False
st.session_state["username"] = None
st.switch_page("pages_app/dashboard.py")