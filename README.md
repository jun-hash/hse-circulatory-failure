# HSE Final Project — Circulatory Failure in the ICU

순환부전 조기 예측(Task 2), 표현형(Task 3), 수액·승압제 MDP 정책(Task 4)과 데이터 준비(Task 1)를 한 파이프라인으로 수행한 프로젝트. 자세한 내용은 `report.md`.

## 실행
1. 과제 parquet 6개를 `dataset/`에 둔다 (`static.parquet`, `d_items.parquet`, `observation.parquet`, `input.parquet`, `output.parquet`, `procedure.parquet`).
2. `uv sync` (Python 3.12). macOS에서 LightGBM은 `brew install libomp`가 필요하다.
3. `notebook.ipynb`를 Restart & Run All. `output/cache`가 없으면 전처리와 학습을 처음부터 수행한다 (M4 Pro 약 23분, 처음부터 실행해 커밋된 지표와 동일함을 확인).
4. 테스트: `uv run pytest`.

## 산출물
- `report.md` — 구조, 전처리 근거, 타깃·라벨, Task 2–4 방법과 결과
- `docs/decisions.md` — 결정 · 선택 · 근거 · 대안 표
- `output/` — 표(csv), 그림(png), 모델
- `output/figures/slides/HSE_circulatory_failure_en.pptx / .pdf` — 발표자료 영어판
- `output/figures/slides/HSE_circulatory_failure_ko.pptx / .pdf` — 발표자료 한국어판 (Pretendard 글꼴, 발표자 노트는 둘 다 한국어)
  - 재생성: `PPTX_SKILL=<pptx skill dir> slides/export_pdf.sh` — 두 언어 pptx 생성 → Keynote로 PDF 내보내기 → `slides/render/`에 QA 이미지 (Pretendard 설치 필요: `brew install --cask font-pretendard`)
  - 발표 그림 중 lead time·lactate 절제 막대그래프는 `uv run python scripts/make_slide_figures.py`로 생성
- `scripts/make_submission.sh` — 제출 zip (dataset 제외)
