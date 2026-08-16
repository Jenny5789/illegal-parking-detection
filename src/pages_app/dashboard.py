"""
[홈 페이지] 지금까지 처리한 모든 영상의 요약 정보를 한눈에 보여줌
"""

import glob
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from detector import BASE_DIR
from auth import is_logged_in, logout_button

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
.metric-card {
background: #2A3240;
border: 1px solid #3A4250;
border-radius: 12px;
padding: 18px 20px;
text-align: center;
}
.metric-top-row {
display: flex;
align-items: center;
justify-content: center;
gap: 10px;
}
.metric-icon { font-size: 34px; margin-bottom: 4px; }
.metric-value { font-size: 30px; font-weight: 700; color: #FF8C00; }
.metric-label { font-size: 13px; color: #B8C0CC; margin-top: 4px; }
hr {
margin-top: 0.3rem !important;
margin-bottom: 0.3rem !important;
}
</style>""", unsafe_allow_html=True)


title_col, logout_col = st.columns([9, 1], vertical_alignment="bottom")
with title_col:
    st.title("🏠 홈")
with logout_col:
    if is_logged_in():
        logout_button(key="logout_dashboard")
st.caption("현재까지 분석한 현황입니다.")

events_dir = BASE_DIR / "runs" / "stop_detection"
csv_files = sorted(glob.glob(str(events_dir / "*_events.csv")))

if not csv_files:
    st.info("아직 분석된 영상이 없습니다. 왼쪽 메뉴에서 '분석' 페이지로 이동해 영상을 처리해보세요.")
    st.stop()

frames = []
for f in csv_files:
    video_name = Path(f).stem.replace("_events", "")
    df = pd.read_csv(f)
    df["video"] = video_name
    # CSV 파일 자체의 수정 시각을 별도로 기록해서, 진짜 최근 분석 순 정렬에 사용
    df["file_mtime"] = Path(f).stat().st_mtime
    frames.append(df)

all_events = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
non_empty = all_events.dropna(how="all")
avg_duration = non_empty["still_duration_sec"].mean() if not non_empty.empty else 0


def metric_card(col, icon, value, label):
    with col:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-top-row">'
            f'<span class="metric-icon">{icon}</span>'
            f'<span class="metric-value">{value}</span>'
            f'</div>'
            f'<div class="metric-label">{label}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


col1, col2, col3 = st.columns(3)
metric_card(col1, "📹", len(csv_files), "분석한 영상 수")
metric_card(col2, "🚨", len(non_empty), "전체 감지 건수")
metric_card(col3, "⏱️", f"{avg_duration:.1f}초" if not non_empty.empty else "-", "평균 정지 지속시간")

st.write("")

list_col, preview_col = st.columns(2)

with list_col:
    st.subheader("🚨 영상별 감지 건수")
    table_box = st.container(height=200, border=False)
    with table_box:
        if not non_empty.empty:
            counts = non_empty.groupby("video").size().reset_index(name="감지 건수")
            counts = counts.rename(columns={"video": "영상"})
            st.dataframe(counts, width='stretch', hide_index=True)
        else:
            st.info("감지된 불법주정차 이벤트가 아직 없습니다.")

    st.write("")
    st.subheader("📍 ROI 등록 현황")
    roi_box = st.container(height=200, border=False)
    with roi_box:
        rois_path = BASE_DIR / "rois.json"
        rois_data = {}
        if rois_path.exists():
            with open(rois_path, "r", encoding="utf-8") as f:
                rois_data = json.load(f)

        analyzed_videos = sorted(Path(f).stem.replace("_events", "") for f in csv_files)
        roi_table = pd.DataFrame({
            "영상": analyzed_videos,
            "ROI 등록": ["✅ 등록됨" if v in rois_data else "❌ 미등록" for v in analyzed_videos],
        })
        st.dataframe(roi_table, width='stretch', hide_index=True)


with preview_col:
    st.subheader("📹 감지 미리보기 (최근 5건)")
    preview_box = st.container(height=500, border=False)
    with preview_box:
        if non_empty.empty:
            st.info("표시할 감지 이벤트가 없습니다.")
        else:
            # 최근 분석한 영상 순으로 정렬 (같은 영상 안에서는 프레임이 늦은 이벤트가 위로)
            recent = non_empty.sort_values(["file_mtime", "frame"], ascending=False).head(5)
            for _, row in recent.iterrows():
                cols = st.columns([1, 3])
                with cols[0]:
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
                with cols[1]:
                    st.write(f"영상: {row['video']} \u00A0\u00A0·\u00A0\u00A0 ID: {row['track_id']}")
                    st.write(f"감지 시작: {row['timestamp']} \u00A0\u00A0·\u00A0\u00A0 {row['still_duration_sec']}초 정지")
                st.divider()