"""
[감지 로그 페이지] runs/stop_detection/의 모든 <영상이름>_events.csv를 모아
캡처 사진과 함께 표 형태로 보여줌 + 정렬/타임스탬프 재생 기능
"""

import glob
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from auth import logout_button
from detector import BASE_DIR

st.markdown("""<style>
[data-testid="stAppViewContainer"] .block-container {
max-width: 1300px;
height: 900px;
overflow-y: auto;
margin-left: auto;
margin-right: auto;
padding-top: 1.5rem;
padding-bottom: 0.5rem;
border: 3px solid #3A4250;
border-radius: 12px;
}
hr {
margin-top: 0.3rem !important;
margin-bottom: 1rem !important;
}
</style>""", unsafe_allow_html=True)

title_col, logout_col = st.columns([9, 1], vertical_alignment="bottom")
with title_col:
    st.title("📋 감지 로그")
with logout_col:
    logout_button(key="logout_logs")
st.caption("지금까지 분석한 영상의 불법주정차 감지 기록입니다.")


def find_video_path(video_name: str):
    """data 폴더에서 확장자 상관없이 영상 이름으로 파일 찾기"""
    for ext in ["mp4", "mov", "avi"]:
        candidate = BASE_DIR / "data" / f"{video_name}.{ext}"
        if candidate.exists():
            return candidate
    return None


events_dir = BASE_DIR / "runs" / "stop_detection"
csv_files = sorted(glob.glob(str(events_dir / "*_events.csv")))

if not csv_files:
    st.info("아직 분석된 영상이 없습니다. '분석' 페이지에서 영상을 먼저 처리해주세요.")
    st.stop()

frames = []
for f in csv_files:
    video_name = Path(f).stem.replace("_events", "")
    df = pd.read_csv(f)
    if df.empty:
        continue
    df["video"] = video_name
    frames.append(df)

if not frames:
    st.info("분석된 영상은 있지만, 감지된 불법주정차가 없습니다.")
    st.stop()

all_events = pd.concat(frames, ignore_index=True)

#  필터/정렬 UI
with st.container(border=True):
    st.markdown("**🔍 검색 조건**")
    filter_col1, filter_col2 = st.columns([1, 1], gap="large")

    with filter_col1:
        label_col, input_col = st.columns([1, 3], vertical_alignment="center")
        with label_col:
            st.write("영상 필터")
        with input_col:
            video_options = ["전체"] + sorted(all_events["video"].unique().tolist())
            selected_video = st.selectbox("영상 필터", video_options, label_visibility="collapsed")

    with filter_col2:
        label_col2, input_col2 = st.columns([1, 3], vertical_alignment="center")
        with label_col2:
            st.write("정렬")
        with input_col2:
            sort_option = st.selectbox("정렬", ["최근순", "오래된순"], label_visibility="collapsed")

filtered = all_events if selected_video == "전체" else all_events[all_events["video"] == selected_video]

if sort_option == "최근순":
    filtered = filtered.sort_values("seconds", ascending=False)
else:
    filtered = filtered.sort_values("still_duration_sec", ascending=False)

st.divider()

st.markdown("##### 📋 감지된 이벤트 목록")

# 타임스탬프 재생 (카드에서 "영상 바로 보기" 누르면 여기 표시) 
if st.session_state.get("log_selected_video") and st.session_state.get("log_selected_seconds") is not None:
    video_path = find_video_path(st.session_state["log_selected_video"])
    if video_path:
        st.markdown(f"**▶ 재생 중: {st.session_state['log_selected_video']}** "
                    f"({st.session_state['log_selected_seconds']:.0f}초 지점부터)")
        st.video(str(video_path), start_time=int(st.session_state["log_selected_seconds"]))
        if st.button("닫기", key="close_player"):
            st.session_state["log_selected_video"] = None
            st.session_state["log_selected_seconds"] = None
            st.rerun()
        st.divider()

        # 목록이 길어서 버튼이 화면 아래쪽에 있었을 수 있으니, 재생 화면이 보이도록
        # 스크롤 영역(.block-container)을 맨 위로 자동으로 올려줌
        components.html("""<script>
var bc = window.parent.document.querySelector('.block-container');
if (bc) { bc.scrollTop = 0; }
</script>""", height=0)

# 이벤트 목록 
if filtered.empty:
    st.info("조건에 맞는 이벤트가 없습니다.")
else:
    ROWS_PER_LINE = 2
    rows_list = filtered.to_dict("records")
    for i in range(0, len(rows_list), ROWS_PER_LINE):
        line_chunk = rows_list[i:i + ROWS_PER_LINE]
        line_cols = st.columns(ROWS_PER_LINE)
        for col, row in zip(line_cols, line_chunk):
            with col:
                with st.container(border=True):
                    inner_cols = st.columns([1, 2])
                    with inner_cols[0]:
                        capture_path = row.get("capture_path", "")
                        if isinstance(capture_path, str) and capture_path:
                            candidate = Path(capture_path)
                            full_path = candidate if candidate.is_absolute() else BASE_DIR / candidate
                            if full_path.exists():
                                st.image(str(full_path), width='stretch')
                            else:
                                st.write("(캡처 없음)")
                        else:
                            st.write("(캡처 없음)")
                    with inner_cols[1]:
                        st.write(f"**영상**: {row['video']}")
                        st.write(f"**차량 ID**: {row['track_id']}")
                        st.write(f"**감지 시점**: {row['timestamp']} ({row['seconds']}초)")
                        st.write(f"**정지 지속시간**: {row['still_duration_sec']}초")
                    if st.button("▶ \u00A0\u00A0 영상 바로 보기", key=f"play_{row['video']}_{row['track_id']}_{row['frame']}",
                                 width='stretch'):
                        st.session_state["log_selected_video"] = row["video"]
                        st.session_state["log_selected_seconds"] = row["seconds"]
                        st.rerun()