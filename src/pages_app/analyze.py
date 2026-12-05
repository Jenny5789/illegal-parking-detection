"""
[분석 페이지] 영상 업로드 → 설정 조절 → 탐지/추적/정지판단 실행 → 결과 확인
- detector.py의 로직을 그대로 재사용, 이 파일은 화면 연결 역할만 함
- main.py의 멀티페이지 구조에서 하나의 페이지로 동작 (단독 실행 안 함)
"""

import subprocess
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from auth import logout_button
from detector import BASE_DIR, load_roi_polygons, resolve_capture_path, run_stop_detection

RESULT_BOX_HEIGHT = 560

def to_browser_compatible(src_path: Path) -> Path:
    dst_path = src_path.with_name(src_path.stem + "_h264.mp4")
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(src_path),
                "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                "-loglevel", "error",
                str(dst_path),
            ],
            check=True,
        )
        return dst_path
    except Exception as e:
        st.warning(f"영상 변환(ffmpeg) 실패, 원본 코덱으로 표시 시도: {e}")
        return src_path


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
[data-testid="stFileUploaderFileName"] { font-size: 1.05rem !important; }
section[data-testid="stFileUploaderDropzone"] small { font-size: 0.95rem !important; }
.popover-subheader { font-size: 1rem; font-weight: 600; margin: 0.6rem 0 0.3rem; }
.st-key-run_btn button, .st-key-reset_btn button {
height: 68px;
}
[data-testid="stAlert"] p {
font-size: 0.85rem !important;
}
</style>""", unsafe_allow_html=True)

header_col, logout_col = st.columns([9, 1], vertical_alignment="bottom")
with header_col:
    st.title("🚗 CCTV 불법주정차 탐지 시스템")
with logout_col:
    logout_button(key="logout_analyze")
st.caption("YOLOv8 + DeepSORT 기반 정지 판단 로직을 웹에서 바로 테스트해볼 수 있습니다.")

# 파일 업로더를 초기화(리셋)하기 위한 트릭: key에 들어가는 숫자를 바꾸면
# 업로더가 완전히 새로운 위젯으로 취급되어 업로드했던 파일이 비워짐
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0
if "analysis_started" not in st.session_state:
    st.session_state.analysis_started = False

title_col, spacer, settings_col = st.columns([4, 4, 1.5])

with title_col:
    st.markdown("### 📤 영상 업로드")

with settings_col:
    with st.popover("⚙️ 세부 설정"):
        st.markdown('<div class="popover-subheader">정지 판단 기준</div>', unsafe_allow_html=True)
        movement_threshold_ratio = st.slider(
            "이동거리 임계값 (박스 크기 대비 %)", min_value=1.0, max_value=10.0, value=3.0, step=0.5,
            help="차량 박스 대각선 길이 대비 이 비율(%) 이하로 움직이면 '정지'로 카운트. "
                 "고정 픽셀이 아니라 비율이라 화면 속 거리(원근)와 무관하게 공정하게 판단됨",
        ) / 100.0
        still_seconds = st.slider(
            "정지 지속시간 임계값 (초)", min_value=1.0, max_value=30.0, value=10.0, step=0.5,
            help="이 시간 이상 계속 정지 상태면 '불법 주정차'로 플래그",
        )

        st.markdown('<div class="popover-subheader">오클루전(가림) 대응</div>', unsafe_allow_html=True)
        reid_grace_seconds = st.slider(
            "재연결 유예시간 (초)", min_value=1.0, max_value=15.0, value=5.0, step=0.5,
            help="정차 중이던 차가 다른 차/사람에 가려져 추적 ID가 바뀌어도, "
                 "사라진 뒤 이 시간 안에 비슷한 위치에서 다시 나타나면 같은 차로 보고 "
                 "정지 시간을 이어서 셈. 교통량이 많은 영상이면 값을 늘려보세요.",
        )

        st.markdown('<div class="popover-subheader">ROI 판정 기준</div>', unsafe_allow_html=True)
        roi_overlap_threshold = st.slider(
            "ROI 겹침 비율 (%)", min_value=10, max_value=100, value=50, step=10,
            help="차량 박스 면적 중 이 비율(%) 이상이 ROI 안에 들어와야 판단 대상으로 인정. "
                 "ROI를 딱 맞춰 그리기 어려울 때, 값을 낮추면 좀 더 여유 있게 인정돼요.",
        ) / 100.0

        st.markdown('<div class="popover-subheader">탐지 모델 설정</div>', unsafe_allow_html=True)
        conf = st.slider("Confidence threshold", min_value=0.1, max_value=0.9, value=0.3, step=0.05)
        model_name = "yolov8m.pt"  # n/s/m 비교 실험 결과, m이 재현율(놓치지 않는 능력)이 더 우수해 채택
        imgsz = st.selectbox("추론 해상도 (imgsz)", options=[640, 1280], index=1)

upload_col, run_col, reset_col = st.columns([3, 2, 1])

with upload_col:
    uploaded = st.file_uploader(
        " ", type=["mp4", "mov", "avi"], key=f"uploader_{st.session_state.uploader_key}",
        label_visibility="collapsed",
    )
    st.caption("mp4 / mov / avi · 새 영상을 올리면 기존 영상이 대체됩니다")

with run_col:
    run_button = st.button("🚀 분석 시작", type="primary", disabled=uploaded is None, width='stretch', key="run_btn")

with reset_col:
    reset_button = st.button("🔄 초기화", width='stretch', key="reset_btn")

if reset_button:
    st.session_state.uploader_key += 1
    st.session_state.analysis_started = False
    st.rerun()

if run_button and uploaded is not None:
    st.session_state.analysis_started = True

# 분석이 시작되면 원본 영상은 접어서(기본 닫힘) 화면 공간을 분석중/결과 쪽에 더 내어줌
with st.expander("📹 원본 영상", expanded=not st.session_state.analysis_started):
    if uploaded is None:
        st.info("위에서 영상을 업로드하면 여기 미리보기가 표시됩니다.")
    else:
        st.video(uploaded)

# 분석 시작 시: 영상 저장 + ROI 확인을 먼저 해서, 필요하면 이 자리(원본영상 expander 바로 아래)에
# 경고를 눈에 잘 띄게 보여줌 (예전엔 이 경고가 "분석 중" 칸 안쪽에 묻혀서 나왔었음)
if run_button and uploaded is not None:
    video_name = Path(uploaded.name).stem
    original_suffix = Path(uploaded.name).suffix  # 원본 확장자(.mp4/.mov/.avi 등)를 그대로 유지
    video_path = BASE_DIR / "data" / f"{video_name}{original_suffix}"
    video_path.parent.mkdir(parents=True, exist_ok=True)
    with open(video_path, "wb") as f:
        f.write(uploaded.getbuffer())

    roi_polygons = load_roi_polygons(video_name)

    if roi_polygons is None:
        warn_col, btn_col = st.columns([4, 1])
        with warn_col:
            st.warning(
                f"⚠️ '{video_name}'에 등록된 ROI가 없어 전체 프레임을 판단 대상으로 사용합니다. "
                "신호 대기, 지나가는 차 등도 함께 판단되어 오탐이 늘어날 수 있어요. "
                "정확한 판단을 위해 ROI 지정을 권장합니다."
            )
        with btn_col:
            if st.button("📍 ROI 지정하러 가기 →", key="go_roi_manage", width='stretch'):
                st.session_state["roi_preselect_video"] = video_name
                st.switch_page("pages_app/roi_manage.py")

analyze_col, result_col = st.columns(2)

with analyze_col:
    st.subheader("🔄 분석 중")
    analyze_box = st.container(border=False)
    if not st.session_state.analysis_started:
        with analyze_box:
            st.info("'분석 시작'을 누르면 여기에 실시간 처리 화면이 표시됩니다.")

with result_col:
    st.subheader("✅ 분석 결과")
    result_box = st.container(border=False)
    if not st.session_state.analysis_started:
        with result_box:
            st.info("분석이 끝나면 결과 영상과 감지 목록이 표시됩니다.")

if run_button and uploaded is not None:
    output_path = BASE_DIR / "runs" / "stop_detection" / f"{video_name}_flagged.mp4"
    log_path = BASE_DIR / "runs" / "stop_detection" / f"{video_name}_events.csv"

    with analyze_box:
        progress_bar = st.progress(0, text="분석 준비 중...")
        live_preview = st.empty()

        def update_progress(frame_idx, total_frames, frame):
            pct = min(frame_idx / total_frames, 1.0) if total_frames else 0.0
            progress_bar.progress(pct, text=f"{frame_idx}/{total_frames} 프레임 처리 중...")
            # OpenCV는 BGR 순서로 색을 다루는데, 화면 표시는 RGB 순서라 변환 필요
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            live_preview.image(rgb_frame, caption="처리 중인 프레임 (차량 박스 실시간 표시)", width='stretch')

        run_stop_detection(
            video_path=video_path,
            output_path=output_path,
            log_path=log_path,
            conf=conf,
            max_age=60,
            n_init=3,
            movement_threshold_ratio=movement_threshold_ratio,
            still_seconds=still_seconds,
            reid_grace_seconds=reid_grace_seconds,
            roi_overlap_threshold=roi_overlap_threshold,
            roi_polygons=roi_polygons,
            model_name=model_name,
            imgsz=imgsz,
            progress_callback=update_progress,
            progress_every=5,
        )

        progress_bar.progress(1.0, text="분석 완료")

    with result_box:
        st.success("분석 완료!")

        playable_path = to_browser_compatible(output_path)
        st.video(str(playable_path))
        st.caption("결과 영상")

    st.divider()
    st.markdown("### 📋 감지된 불법주정차 이벤트")
    if log_path.exists():
        df = pd.read_csv(log_path)
        if df.empty:
            st.info("이번 조건으로는 감지된 불법주정차가 없습니다. 임계값을 조절해보세요.")
        else:
            st.metric("총 감지 건수", len(df))

            CARDS_PER_ROW = 4
            rows = df.to_dict("records")
            for i in range(0, len(rows), CARDS_PER_ROW):
                row_chunk = rows[i:i + CARDS_PER_ROW]
                card_cols = st.columns(CARDS_PER_ROW)
                for col, row in zip(card_cols, row_chunk):
                    with col:
                        with st.container(border=True):
                            capture_path = resolve_capture_path(row.get("capture_path"))
                            if capture_path and capture_path.exists():
                                st.image(str(capture_path), width='stretch')
                            else:
                                st.write("(캡처 이미지 없음)")
                            st.markdown(f"**ID {row['track_id']}**")
                            st.caption(f"{row['timestamp']} ({row['seconds']}초) · {row['still_duration_sec']}초 정지")
    else:
        st.info("로그 파일이 생성되지 않았습니다.")