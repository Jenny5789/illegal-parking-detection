"""
[로그인 페이지] 비로그인 상태에서만 노출되는 탭
"""

import streamlit as st

from auth import is_logged_in, login_form

st.title("🔑 로그인")

if is_logged_in():
    st.success("이미 로그인되어 있습니다.")
else:
    login_form()