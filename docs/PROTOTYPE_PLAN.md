# Tactile-Artwork 프로토타입 기획서

이 문서는 제안서가 목표로 하는 흐름과, 지금 저장소 코드가 그중에서 어디까지 하는지 적는다. 상태 표시는 아래 네 가지다.

| 표시 | 뜻 |
| --- | --- |
| 구현됨 | 현재 코드에서 동작한다. |
| 일부 | 목표 중 좁은 범위만 동작한다. |
| 미구현 | 계획이다. 코드가 없다. |
| 저장된 결과만 | 예전에 만든 JSON은 저장소에 있다. 그 결과를 다시 만드는 현재 스크립트는 없다. |

## 1. 한눈에 보는 상태

제안서의 그림 6, 9, 17은 한 줄로 이어진다. 작품을 영역으로 나누고, 그 영역을 촉각 그래픽으로 단순화한 뒤, 사용자가 닿은 위치에 맞는 설명을 보여 준다.

| 단계 | 상태 | 지금 코드 |
| --- | --- | --- |
| 작품 JSON 검사 | 일부 | 필수 필드, 영역 ID, 정규화 다각형, 관계의 대상 ID만 검사한다. |
| SAM 3로 영역 후보 만들기 | 일부 | 텍스트 프롬프트 분할, 마스크, 다각형, 검토용 오버레이가 있다. 프롬프트 없는 자동 분할 스크립트는 없다. |
| 후보를 사람이 고치고 승인하기 | 미구현 | 결과를 `approval: "pending"`으로 저장할 뿐이다. 병합, 분할, 경계 수정, 승인 UI가 없다. |
| 60×40 영역 ID 격자 | 구현됨 | 다각형을 칸마다 영역 ID로 채운다. 배경은 `0`이다. 촉각 그림은 아니다. |
| 촉각 그래픽 | 미구현 | 윤곽 선화, SVG, 흑백 래스터, 디스플레이용 이미지가 없다. |
| TactileNet 비교 | 미구현 | 코드에 연결되어 있지 않다. |
| 영역과 설명을 묶는 Semantic Chunk | 일부 | 작품 설명, 영역 설명, 입력에 이미 있는 감각 정보만 청크로 만든다. |
| 닿은 위치의 한국어 답과 영역 강조 | 일부 | 템플릿 답변과 강조 다각형이 있다. 미승인 자료도 답에 쓰며, LLM은 쓰지 않는다. |
| 로컬 웹 화면 | 구현됨 | 이미 저장해 둔 《해바라기》와 《침실》 결과를 보여 준다. |

전문가가 만든 촉각 그래픽, 정답 영역, 공식 작품 설명, 학습된 촉각 모델은 이 저장소에 없다. SAM 3가 나눈 마스크는 검수 전의 후보이며, 그 자체를 촉각 그래픽이나 정답으로 보지 않는다.

## 2. 제안서에서 가져온 목표

- **그림 6, 제안서 11쪽.** 주요 객체, 윤곽, 영역, 공간 관계를 추려 촉각으로 읽을 수 있게 단순화하고, 작품 자료와 연결한다.
- **그림 9, 제안서 14쪽.** 그 영역을 R1, R2 같은 ID로 나누고, 예시처럼 60×40 표시 격자에 맞춘다.
- **그림 17, 제안서 22쪽.** 접촉 위치를 Region ID로 바꾼 뒤, 그 영역의 자료로 설명하고 해당 영역을 강조한다.

여기서 Region은 촉각 디스플레이에서 하나의 ID로 가리킬 공간이다. Object는 꽃병이나 인물 같은 의미 단위다. 하나의 객체가 여러 Region으로 나뉠 수 있고, 하나의 Region이 여러 객체를 담을 수도 있다. 이 구분은 목표 모델이다. 현재 JSON의 `objects`는 Region 안에 적힌 이름 목록일 뿐, 별도 Object 항목이 아니다.

목표 네 가지는 다음과 같다.

1. 작품 이미지에서 영역 후보를 자동으로 얻는다.
2. 원작의 구도와 중요한 위치 관계를 유지한 채, 촉각으로 구분되는 영역으로 단순화한다.
3. Region ID와 작품 자료를 연결해, 위치를 지정하면 설명하게 한다.
4. 자동 분할, 사람이 고친 결과, 촉각 그래픽을 서로 구분해서 저장하고 나중에 평가할 수 있게 한다.

처음 범위에서 빼 두는 일도 있다. 이미지 한 장으로 촉각 그래픽 모델을 학습하지 않는다. 모델이 추정한 질감을 측정된 재질처럼 말하지 않는다. 전문가와 사용자 평가 없이 자동 결과가 촉각 접근성 기준을 통과했다고 말하지 않는다.

## 3. 지금 실행할 수 있는 것

저장소 루트, Python 3.10 이상에서 세 가지가 동작한다.

**주석으로 격자와 답을 만들기.** `examples/artwork.json`은 합성 예시다. `tacgen.pipeline`이 이 파일을 읽어 60×40 영역 ID 격자를 만들고, 좌표에 해당하는 영역을 찾아 한국어 문장을 만든다. CLI는 그 격자와 청크를 JSON으로 저장한다.

```powershell
python -m tacgen.cli examples/artwork.json --out output/demo-map.json
python -m tacgen.cli examples/artwork.json --point 0.5 0.6 --question "인물은 어디에 있나요?"
python -m unittest discover -s tests -v
```

좌표는 왼쪽 위가 원점인 `[0, 1]`이다. 겹친 다각형은 `tactile_priority`가 높은 영역이 칸을 가져가고, 우선순위가 같으면 `region_id` 순서를 따른다.

**저장해 둔 결과로 웹 화면 보기.** `python scripts/web_app.py` 후 `http://127.0.0.1:8765`. 《해바라기》는 `data/sunflower_prompt_artwork.json`, 《침실》은 `data/bedroom.json`을 쓴다. 새 이미지를 업로드해서 분할하지는 않는다.

**SAM 3로 새 후보 만들기.** `scripts/segment_sam3.py`는 텍스트 프롬프트가 있을 때만 동작한다. 프롬프트마다 마스크 PNG, 정규화 다각형, 점수, 면적, 박스를 저장하고 `approval`을 `pending`으로 둔다. 마스크끼리의 위치 관계도 `pending` 후보로 붙인다. 검토용 그림은 `<이미지 이름>_sam3_overlay.png`다. 모델 패키지와 체크포인트는 저장소에 없고, Hugging Face 접근 승인이 필요하다. 실행 환경은 README의 SAM 3 절을 따른다.

`data/bedroom_auto.json`은 `mode: "auto"`인 저장 결과다. 현재 스크립트에는 프롬프트 없이 후보를 만드는 경로가 없다.

## 4. 기능별로 무엇이 있고 무엇이 없는가

### 4.1 입력 검사

**일부.** `validate_artwork`는 다음을 거부한다.

- `artwork` 객체, `schema_version`, `artwork_id`, `title`이 없는 파일
- `display.width`와 `display.height`가 양의 정수가 아닌 파일
- 영역이 없거나 `region_id`가 중복된 파일
- 점이 3개 미만이거나, 좌표가 0에서 1 사이가 아닌 다각형
- 관계의 `target_region_id`가 없는 영역

검사하지 않는 것은 파일 해시, 마스크와 다각형의 일치, Object·Candidate·Chunk ID, 승인인데 출처가 없는 설명, 격자에서 영역이 사라졌는지다. JSON Schema 파일과 스키마 CI도 없다.

### 4.2 SAM 3 분할

**일부.** [SAM 3](https://github.com/facebookresearch/sam3)는 짧은 문구에 해당하는 물체 마스크를 찾는 모델이다. 촉각 그래픽을 설계하는 모델이 아니다.

현재 스크립트는 개념 프롬프트 모드만 실행한다. 해바라기에서 시험한 프롬프트는 `sunflower head`(해바라기 꽃송이), `vase`(꽃병), `plant stem`(줄기), `plant leaf`(잎)이다. 점수 기본 임계값은 0.25, 최소 면적은 32픽셀이다. 작은 마스크와 낮은 점수는 버린다. 실행 기록에는 모델 ID, 프롬프트, 임계값, `needs_curator_review` 상태가 들어간다.

아직 없는 것은 다음과 같다.

- 프롬프트 없는 자동 후보 생성
- 체크포인트 버전, 설정 해시, 실행 시각
- 최종 Region과 분리된 `candidate_id`. 지금은 실행 순서대로 `R01`, `R02`를 바로 부여한다.
- 원시 마스크를 그대로 둔 채, 수정본만 따로 기록하는 구조
- 사람이 후보를 수락, 거부, 병합, 분할하거나 경계를 고치는 절차

같은 꽃송이가 여러 번 잡히거나 줄기와 잎이 겹치면, 꽃잎 하나하나를 영역으로 두기보다 꽃송이, 꽃병, 줄기, 잎처럼 손으로 구분할 수 있는 큰 영역으로 묶는 것이 목표다. 그 병합은 사람이 해야 하며 코드가 해 주지 않는다.

### 4.3 영역 ID 격자

**구현됨.** `rasterize`가 정규화 다각형을 60×40 격자로 만든다. 각 칸의 값은 Region ID이고 배경은 `0`이다. CLI의 `--out` 파일에 `region_id_grid`로 저장된다.

이 격자는 나중에 만들 촉각 그래픽과 ID를 맞추기 위한 데이터다. 윤곽선 그림이 아니고, 점자 디스플레이에 올릴 이미지도 아니다. 격자에서 승인된 영역이 사라졌는지 검사하지 않고, 최소 폭이나 간격도 재지 않는다. 장치별로 버전을 나눈 render manifest도 없다.

### 4.4 촉각 그래픽

**미구현.** 목표 기준선은 색과 붓 터치 대신 Region ID와 윤곽을 남기는 결정적 변환이다. 같은 입력이면 같은 SVG 또는 흑백 래스터가 나와야 하고, 그 파일의 ID는 격자와 설명의 ID와 같아야 한다. 그 렌더러는 없다.

[TactileNet](https://arxiv.org/abs/2504.04722)은 Stable Diffusion 1.5와 객체별 어댑터로 엠보싱용 선화를 만드는 연구다. 촉각 선화의 스타일과 사람 검수 방식을 참고할 가치는 있다. 다만 공개 데이터는 반 고흐의 화면 구성처럼 여러 대상이 배치된 작품을 학습한 것이 아니고, 생성 과정에서 형태와 위치가 바뀔 수 있다. 그래서 주 렌더러로 쓰지 않는다. 연결 코드, 재현 실험, 학습은 없다. 데이터와 모델 라이선스는 [데이터셋 카드](https://huggingface.co/datasets/MaiAShaaban/TactileNet)와 [저장소](https://github.com/Adnan-Khan7/TactileNet)를 따로 확인해야 한다.

촉각 그래픽을 만들게 되면 순서는 이렇다. 먼저 승인된 Region만으로 기준선 그래픽을 만든다. 그다음 TactileNet류 결과를 같은 작품에서 나란히 비교한다. 원작과 전문가 그래픽 쌍이 충분히 모이고 권리가 확인되기 전에는 직접 학습하지 않는다.

### 4.5 설명 청크와 질의응답

**일부.** Semantic Chunk는 작품 설명과 Region ID를 한 덩어리로 묶는 단위다. 현재 `semantic_chunks`가 만드는 종류는 세 가지다.

- `artwork_context`: `artwork.sources[].text`
- `region_description`: `regions[].description`
- `sensory_profile`: 입력 Region에 `sensory_profile`이 이미 있을 때만, 그 객체를 JSON 문자열로 넣는다.

목표에는 있으나 만들지 않는 종류는 `object_description`, `region_relation`, `source_excerpt`다. 관계 문장은 청크로 풀지 않고 Region의 `relations` 배열에 둔다. 청크에는 원문 위치, 페이지, 생성 방법, 버전이 없다.

답변은 `answer`의 한국어 템플릿이다. 질문 단어로 셋 중 하나를 고른다.

- 관계 질문에는 마스크 위치로 계산한 관계 후보를 최대 세 개 말한다.
- 위치 질문에는 다각형 중심이 화면의 어느 쪽인지 말하고, 영역 설명이 있으면 붙인다.
- 그 밖의 질문에는 영역 이름, SAM 3 점수, 영역 설명을 말한다.

점을 지정하지 않으면 작품 전체 설명 청크에서 단어가 겹치는 것을 최대 세 개 고른다. 응답에는 `highlight_polygon`이 들어 있어 화면에서 그 영역을 칠할 수 있다.

계획과 다른 동작이 하나 있다. 기획은 미승인 후보를 사실 답변의 근거로 쓰지 않는 것이다. 현재 코드는 `approval`이 `approved`가 아니면 문장 앞에 후보임을 알리지만, 그 설명 텍스트는 그대로 답에 넣는다. `tests/test_pipeline.py`의 `test_unapproved_text_is_still_used`가 이 동작을 고정해 두었다. 벡터 검색, LLM, 음성 안내, 경계에 닿았을 때의 인접 영역 제안은 없다.

### 4.6 로컬 웹 앱

**구현됨.** 작품 선택, 그림 클릭, 목록의 영역 선택, 질문, 답, 영역 강조가 저장된 JSON과 오버레이로 동작한다. 서버는 localhost만 받는다. 검수자가 영역을 수정하는 화면은 아니다.

## 5. 데이터 형식

지금 읽는 파일과 앞으로의 목표 형식은 다르다.

**현재 합성 예시, `schema_version` `0.1`.** `examples/artwork.json`. 필드 묶음은 `artwork`, `display`, `regions`다. Region은 `polygon`, `description`, `relations`, `approval`을 직접 가진다.

**현재 SAM 3 출력, `schema_version` `0.2`.** `scripts/segment_sam3.py`가 쓴다. 여기에 `segmentation`, `mask_path`, `source_prompt`, `confidence`, `bounding_box_xyxy`가 더해지고, 모든 영역의 `approval`은 `pending`이다. `data/sunflower.json`과 웹 앱이 읽는 두 JSON이 이 계열이다.

**목표 계약, `schema_version` `0.3`.** 아직 검증기도 없고 어떤 코드도 이 형식으로 쓰지 않는다. 큰 마스크는 JSON 안에 넣지 않고 경로와 체크로 가리킨다. 목표 형태는 아래와 같다.

```json
{
  "schema_version": "0.3",
  "artwork": {
    "artwork_id": "artwork-001", "title": "작품명", "artist": "작가명",
    "image": {"path": "data/artwork.jpeg", "width": 1200, "height": 900, "sha256": "...", "coordinate_origin": "top_left"},
    "sources": [{"source_id": "museum-001", "kind": "official_description", "uri": "...", "locator": "작품 설명", "text": "...", "approval": "approved"}]
  },
  "segmentation": {
    "segmentation_id": "seg-run-001", "model": "facebook/sam3", "model_version": "...",
    "mode": "auto", "prompt_config": null, "parameters": {"score_threshold": 0.25},
    "created_at": "2026-10-07T00:00:00Z", "status": "needs_curator_review"
  },
  "objects": [{"object_id": "O01", "label": "꽃병", "category": "artifact", "description": "", "approval": "pending", "source_ids": []}],
  "candidates": [{
    "candidate_id": "C001", "segmentation_id": "seg-run-001", "model_label": null,
    "source_prompt": "automatic-mask-generation", "confidence": null,
    "mask_path": "segmentation/artwork/C001.png", "mask_sha256": "...",
    "polygon": [[0.4, 0.2], [0.6, 0.2], [0.6, 0.4]], "bbox_xyxy_normalized": [0.4, 0.2, 0.6, 0.4],
    "status": "needs_review"
  }],
  "regions": [
    {
      "region_id": "R01", "label": "꽃병", "object_ids": ["O01"], "source_candidate_ids": ["C001"],
      "geometry": {"source_mask_path": "segmentation/artwork/R01.png", "polygon_normalized": [[0.4, 0.2], [0.6, 0.2], [0.6, 0.4]], "display_mask_path": "render/v1/R01.png"},
      "bbox_xyxy_normalized": [0.4, 0.2, 0.6, 0.4], "description": "화면 중앙 아래쪽의 둥근 꽃병입니다.",
      "tactile_priority": 5, "approval": "approved", "source_ids": ["museum-001"],
      "relations": [{"relation_id": "rel-001", "type": "below", "target_region_id": "R02", "confidence": 1.0, "source": "curator"}],
      "sensory_profile": null
    }
  ],
  "display": {"width": 60, "height": 40, "coordinate_origin": "top_left", "background_id": "0", "overlap_policy": "priority_then_region_id"},
  "render": {"render_id": "render-v1", "region_id_grid_path": "render/v1/region_id_grid.json", "tactile_graphic_path": "render/v1/tactile.svg", "source_geometry_version": "approved-regions-v1"},
  "semantic_chunks": [{
    "chunk_id": "artwork-001:R01:description:v1", "kind": "region_description", "text": "화면 중앙 아래쪽의 둥근 꽃병입니다.",
    "artwork_id": "artwork-001", "object_ids": ["O01"], "region_ids": ["R01"],
    "evidence": [{"source_id": "museum-001", "locator": "문단 2"}], "approval": "approved", "generated_by": "curator", "version": 1
  }]
}
```

좌표 규칙은 현재와 목표가 같다. 왼쪽 위가 원점이고, 다각형은 0에서 1 사이의 x, y다. 상자는 `[x_min, y_min, x_max, y_max]`다. 배경 ID는 `0`이다.

0.3에서 새로 요구하는 것은 별도의 Object, 불변 Candidate, 검수된 Region, 출처 위치, 감각 정보를 사실과 장치 명령으로 나눈 필드, 버전된 촉각 그래픽 경로다. 승인 흐름은 `candidate`, `needs_review`, `approved`, `rejected`를 구분하는 것이다. 확정 전에는 임시 ID를 쓰고, 승인 때 Region ID를 부여한다. ID를 실행 순서에서 만들지 않으며, 합치거나 나눈 뒤에는 이전 ID와 새 ID의 대응을 남긴다.

## 6. 다음에 만들 순서

### 단계 A. 데이터 계약을 현재 코드와 분리한다

**일부.** 최소 검사와 0.1, 0.2 읽기는 된다. 0.3 스키마, ID 규칙, 해시, 변경 이력, 무효 fixture 테스트, `examples/artwork.json`을 0.3으로 읽는 어댑터는 없다.

### 단계 B. 분할 후보와 검수를 나눈다

**일부.** 프롬프트 분할, 마스크, 오버레이, `pending` 저장은 된다. 자동 분할 스크립트, Candidate와 Region의 분리, 검수 동작과 수정 이유는 없다. 끝나려면 저장했다가 다시 읽어도 원본 마스크와 수정된 Region이 둘 다 남아야 한다.

### 단계 C. 촉각 그래픽 기준선을 만든다

**미구현.** 영역 ID 격자만 있다. 승인된 Region으로 SVG 또는 흑백 래스터와 변환 기록을 만들고, 너무 얇거나 붙은 부분은 자동으로 확정하지 말고 경고해야 한다. 끝나려면 필수 Region이 격자, 그래픽, 설명에서 같은 ID로 따라가고, 가능하면 실제 장치나 촉각 샘플에서 확인해야 한다.

### 단계 D. TactileNet은 비교 실험으로만 둔다

**미구현.** 공개 가중치가 재현되는지, 이용 조건이 무엇인지 먼저 확인한다. 같은 영역의 기준선과 나란히 두고 형태, 위치, 복잡도, 읽기 쉬움을 각각 본다. 학습은 보류한다.

### 단계 E. 승인된 자료로만 답하게 한다

**일부.** 좌표에서 Region을 찾고 템플릿으로 답하며 다각형을 돌려주는 경로는 있다. 공식 자료와 큐레이터 글을 출처 종류로 등록하는 일, 미승인 글을 답에서 빼는 일, 근거가 없으면 모른다고 말하는 일은 남아 있다. 강조하는 영역과 응답의 Region ID는 이미 같다.

## 7. 나중에 확인할 것

아래 평가는 아직 구현되지 않았다. 성공을 SAM 3가 마스크를 냈다는 사실만으로 판단하지 않는다. 사람이 고칠 수 있는 Region이 있고, 그 ID가 촉각 그래픽과 맞고, 사용자가 구분할 수 있으며, 답이 승인된 자료에 기대야 한다.

- **데이터.** 중복 ID, 끊긴 참조, 범위 밖 좌표, 출처 없는 승인 문장, 마스크와 다각형과 격자의 왕복 변환.
- **분할.** 전문가 정답이 생긴 뒤에야 mask IoU, 영역 F1, 관계 정확도를 잰다. SAM 결과와 검수 후 결과를 따로 적는다.
- **촉각.** 60×40에서 영역이 사라지거나 붙는 비율, 최소 폭과 간격, 전문가가 고친 양. 장치가 정해지기 전에는 탐색용 숫자로만 쓴다.
- **접촉.** 영역 안, 경계, 배경을 나눠 ID가 맞는지 본다. 제안서의 90%는 표본과 성공 정의를 정한 다음에 판단한다.
- **답변.** 근거 출처가 맞는지, 승인되지 않은 근거를 썼는지, 근거가 없을 때 거절하는지.
- **다른 작품.** 구도가 다른 작품을 두 점 이상 같은 설정으로 돌려 본다. 한 작품의 성공을 일반화의 증거로 쓰지 않는다.
- **사람.** 기준선과 TactileNet 후보를 전문가 검토 뒤, 시각장애인과 저시력 사용자에게 확인한다. 생성 이미지의 닮은 정도로 사용성을 대체하지 않는다.

예상되는 어려움은 다음과 같다.

- 붓 터치와 겹침 때문에 분할이 잘게 쪼개진다. 프롬프트를 나누고, 오버레이를 보고, 사람이 합친다.
- 60×40에서는 작은 꽃잎과 질감이 사라진다. 의미 있는 큰 영역만 남긴다.
- 생성 모델이 구도를 바꿀 수 있다. 영역 마스크 기준선과 비교해 맞지 않으면 버린다.
- 학습에 쓸 원작과 전문가 촉각 그래픽 쌍이 없다. 사용권이 확인되기 전에는 학습하지 않는다.
- SAM 3 체크포인트, GPU, 라이선스를 실행 전에 확인해야 한다.
