"""
[ROI 관리 페이지]
1) rois.json에 등록된 영상들의 ROI를 목록으로 보여주고, 첫 프레임에 그려서 확인
2) 웹 화면에서 마우스 클릭으로 새 ROI(다각형, 여러 개 가능)를 직접 그려서 rois.json에 저장
   (터미널용 pick_roi.py와 완전히 같은 로직을 웹 버전으로 옮긴 것)
"""

import glob
import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from auth import logout_button
from streamlit_image_coordinates import streamlit_image_coordinates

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
</style>""", unsafe_allow_html=True)

title_col, logout_col = st.columns([9, 1], vertical_alignment="bottom")
with title_col:
    st.title("⚙️ ROI 관리")
with logout_col:
    logout_button(key="logout_roi")

rois_path = BASE_DIR / "rois.json"


def load_rois() -> dict:
    if not rois_path.exists():
        return {}
    with open(rois_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_rois(name: str, polygons: list) -> None:
    data = load_rois()
    data[name] = polygons
    with open(rois_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def normalize_polygons(polygons: list) -> list:
    """예전 단일 다각형 형식(점 리스트)이면 감싸서 [다각형들의 리스트]로 정규화"""
    if polygons and isinstance(polygons[0][0], (int, float)):
        return [polygons]
    return polygons


def find_video_path(video_name: str):
    """data 폴더에서 확장자 상관없이 영상 이름으로 파일 찾기"""
    for ext in ["mp4", "mov", "avi"]:
        candidate = BASE_DIR / "data" / f"{video_name}.{ext}"
        if candidate.exists():
            return candidate
    return None


tab_view, tab_create = st.tabs(["📍 등록된 ROI 확인", "✏️ 새 ROI 그리기"])

# 탭 1: 기존 ROI 확인
with tab_view:
    rois_data = load_rois()

    if not rois_data:
        st.info("아직 등록된 ROI가 없습니다. 옆 탭('새 ROI 그리기')에서 만들어보세요.")
    else:
        video_names = sorted(rois_data.keys())

        st.markdown("##### 등록된 영상 미리보기")
        GRID_COLS = 3
        for i in range(0, len(video_names), GRID_COLS):
            row_names = video_names[i:i + GRID_COLS]
            grid_cols = st.columns(GRID_COLS)
            for col, name in zip(grid_cols, row_names):
                with col:
                    thumb_path = find_video_path(name)
                    video_missing = thumb_path is None

                    if not video_missing:
                        cap = cv2.VideoCapture(str(thumb_path))
                        ret, thumb_frame = cap.read()
                        cap.release()
                        if ret:
                            thumb_rgb = cv2.cvtColor(thumb_frame, cv2.COLOR_BGR2RGB)
                            st.image(thumb_rgb, width='stretch')
                        else:
                            video_missing = True

                    if video_missing:
                        st.warning("⚠️ 영상 파일 없음")

                    st.caption(name)

                    if video_missing:
                        if st.button("ROI 기록 삭제", key=f"delete_roi_{name}", width='stretch'):
                            data = load_rois()
                            data.pop(name, None)
                            with open(rois_path, "w", encoding="utf-8") as f:
                                json.dump(data, f, ensure_ascii=False, indent=2)
                            st.rerun()
        st.divider()

        all_video_files = sorted(glob.glob(str(BASE_DIR / "data" / "*")))
        all_video_files = [f for f in all_video_files if Path(f).suffix.lower() in (".mp4", ".mov", ".avi")]
        all_video_names = [Path(f).stem for f in all_video_files]
        unregistered_names = [n for n in all_video_names if n not in rois_data]

        if unregistered_names:
            st.markdown("##### 미등록 영상")
            st.caption("아직 ROI가 지정되지 않은 영상입니다. '새 ROI 그리기' 탭에서 지정해보세요.")
            for i in range(0, len(unregistered_names), GRID_COLS):
                row_names = unregistered_names[i:i + GRID_COLS]
                grid_cols = st.columns(GRID_COLS)
                for col, name in zip(grid_cols, row_names):
                    with col:
                        thumb_path = find_video_path(name)
                        if thumb_path is not None:
                            cap = cv2.VideoCapture(str(thumb_path))
                            ret, thumb_frame = cap.read()
                            cap.release()
                            if ret:
                                thumb_rgb = cv2.cvtColor(thumb_frame, cv2.COLOR_BGR2RGB)
                                st.image(thumb_rgb, width='stretch')
                        st.caption(name)
            st.divider()

        selected = st.selectbox("영상 선택", video_names, key="view_select")

        polygons = normalize_polygons(rois_data[selected])
        st.write(f"**등록된 다각형 개수**: {len(polygons)}")

        video_path = find_video_path(selected)
        if video_path is None:
            st.warning("data 폴더에서 해당 영상 파일을 찾을 수 없어 그림으로는 확인할 수 없습니다. 좌표만 표시합니다.")
            st.json(polygons)
        else:
            cap = cv2.VideoCapture(str(video_path))
            ret, frame = cap.read()
            cap.release()

            if not ret:
                st.warning("영상의 첫 프레임을 읽을 수 없습니다.")
            else:
                for polygon in polygons:
                    polygon_np = np.array(polygon, dtype=np.int32)
                    cv2.polylines(frame, [polygon_np], isClosed=True, color=(0, 140, 255), thickness=4)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                st.image(rgb_frame, caption=f"{video_path.name} - ROI {len(polygons)}개", width='stretch')

        with st.expander("좌표 원본 보기"):
            st.json(polygons)

# 탭 2: 새 ROI 그리기 (마우스 클릭으로 직접)
with tab_create:
    st.caption(
        "이미지를 클릭해서 점을 찍으면 다각형이 그려집니다. "
        "'다음 도형 그리기' → 다음 도형 시작 / '전부 완료 & 저장' → rois.json에 저장"
    )

    data_files = sorted(glob.glob(str(BASE_DIR / "data" / "*")))
    data_files = [f for f in data_files if Path(f).suffix.lower() in (".mp4", ".mov", ".avi")]

    if not data_files:
        st.info("data 폴더에 영상이 없습니다. '분석' 페이지에서 영상을 먼저 업로드해주세요.")
    else:
        video_choices = [Path(f).stem for f in data_files]
        preselect = st.session_state.pop("roi_preselect_video", None)
        default_index = video_choices.index(preselect) if preselect in video_choices else 0
        new_video_name = st.selectbox("ROI를 그릴 영상", video_choices, index=default_index, key="create_select")

        # 영상이 바뀌면 그리던 내용 초기화
        if st.session_state.get("roi_editing_video") != new_video_name:
            st.session_state.roi_editing_video = new_video_name
            st.session_state.roi_current_points = []
            st.session_state.roi_completed_polygons = []
            st.session_state.roi_last_click = None

        video_path = find_video_path(new_video_name)
        cap = cv2.VideoCapture(str(video_path))
        ret, frame = cap.read()
        cap.release()

        if not ret:
            st.warning("첫 프레임을 읽을 수 없습니다.")
        else:
            current_points = st.session_state.roi_current_points

            st.caption(f"완성된 도형 수: {len(st.session_state.roi_completed_polygons)} / 지금 찍은 점: {len(current_points)}개")

            st.markdown("""<style>
.st-key-roi_reset_all button {
border-color: var(--border-danger);
color: var(--text-danger);
}
</style>""", unsafe_allow_html=True)

            work_cols = st.columns([1, 1, 1, 2], gap="small")
            with work_cols[0]:
                if st.button("다음 도형 그리기", disabled=len(current_points) < 3, width='stretch'):
                    st.session_state.roi_completed_polygons.append(list(current_points))
                    st.session_state.roi_current_points = []
                    st.rerun()
            with work_cols[1]:
                if st.button("현재 도형만 초기화", disabled=len(current_points) == 0, width='stretch'):
                    st.session_state.roi_current_points = []
                    st.rerun()
            with work_cols[2]:
                if st.button("전체 초기화", key="roi_reset_all", width='stretch'):
                    st.session_state.roi_current_points = []
                    st.session_state.roi_completed_polygons = []
                    st.rerun()
            with work_cols[3]:
                save_clicked = st.button("✅ 전부 완료 & 저장", type="primary", width='stretch')

            st.divider()

            orig_h, orig_w = frame.shape[:2]
            DISPLAY_MAX_WIDTH = 900
            scale = min(DISPLAY_MAX_WIDTH / orig_w, 1.0)
            disp_w, disp_h = int(orig_w * scale), int(orig_h * scale)
            display_frame = cv2.resize(frame, (disp_w, disp_h))

            canvas = display_frame.copy()
            for poly in st.session_state.roi_completed_polygons:
                pts = np.array(poly, dtype=np.int32)
                cv2.polylines(canvas, [pts], isClosed=True, color=(255, 200, 0), thickness=3)

            for i, (px, py) in enumerate(current_points):
                cv2.circle(canvas, (px, py), 5, (0, 0, 255), -1)
                cv2.putText(canvas, str(i + 1), (px + 6, py - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            if len(current_points) >= 2:
                for i in range(len(current_points) - 1):
                    cv2.line(canvas, current_points[i], current_points[i + 1], (0, 255, 0), 2)

            canvas_rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

            click = streamlit_image_coordinates(canvas_rgb, key="roi_canvas")

            if click is not None and click != st.session_state.roi_last_click:
                st.session_state.roi_last_click = click
                st.session_state.roi_current_points.append((click["x"], click["y"]))
                st.rerun()

            if save_clicked:
                final_polygons = list(st.session_state.roi_completed_polygons)
                if len(current_points) >= 3:
                    final_polygons.append(list(current_points))

                if not final_polygons:
                    st.error("점을 3개 이상 찍어서 도형을 하나 이상 완성해주세요.")
                else:
                    # 화면(축소) 좌표 -> 원본 해상도 좌표로 환산
                    orig_polygons = [
                        [[int(x / scale), int(y / scale)] for x, y in poly]
                        for poly in final_polygons
                    ]
                    save_rois(new_video_name, orig_polygons)
                    st.success(f"'{new_video_name}'의 ROI {len(orig_polygons)}개를 rois.json에 저장했습니다!")
                    st.session_state.roi_current_points = []
                    st.session_state.roi_completed_polygons = []