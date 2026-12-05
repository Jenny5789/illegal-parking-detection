"""감지 로그 페이지의 정렬 옵션. 라벨과 실제 정렬 기준을 한 곳에서 관리."""

# 라벨 -> (정렬 컬럼, 오름차순 여부). seconds는 영상 안에서의 감지 시점
SORT_OPTIONS = {
    "감지 시점 늦은 순": ("seconds", False),
    "감지 시점 빠른 순": ("seconds", True),
    "정지시간 긴 순": ("still_duration_sec", False),
}


def sort_events(events, option: str):
    column, ascending = SORT_OPTIONS[option]
    return events.sort_values(column, ascending=ascending)
