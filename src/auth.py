"""
로그인 상태 관리 및 인증 로직.
비밀번호는 secrets.toml에 SHA-256 해시로만 저장하고, 평문 비교는 하지 않음.
"""

import hashlib

import streamlit as st


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def check_login(username: str, password: str) -> bool:
    try:
        users = st.secrets["auth"]["users"]
    except (KeyError, FileNotFoundError):
        st.error(".streamlit/secrets.toml에 [[auth.users]] 설정이 없습니다. 관리자에게 문의하세요.")
        return False

    password_hash = _hash_password(password)
    for user in users:
        if user["username"] == username and user["password_hash"] == password_hash:
            return True
    return False


def is_logged_in() -> bool:
    return st.session_state.get("logged_in", False)


def login_form():
    st.subheader("🔒 로그인이 필요합니다")
    with st.form("login_form"):
        username = st.text_input("아이디")
        password = st.text_input("비밀번호", type="password")
        submitted = st.form_submit_button("로그인")
    if submitted:
        if check_login(username, password):
            st.session_state["logged_in"] = True
            st.session_state["username"] = username
            st.rerun()
        else:
            st.error("아이디 또는 비밀번호가 올바르지 않습니다.")

def logout_button(key="logout"):
    if st.button("🚪 로그아웃", key=key):
        st.session_state["logged_in"] = False
        st.session_state["username"] = None
        st.rerun()