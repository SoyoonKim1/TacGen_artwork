# Tactile-Artwork

[English](README.md)

이 저장소는 촉각 디스플레이용 촉각 그래픽을 만들기 위한 앞 단계입니다. 촉각 그래픽 자체는 아직 없습니다. 지금의 출력에는 윤곽 선화, SVG, 디스플레이용 이미지가 들어 있지 않습니다.

지금 동작하는 것은 그 그래픽을 만들기 전에 필요한 주석 기반 흐름입니다. 작품 JSON을 검사하고, 영역 다각형을 영역 ID로 채운 60 × 40 격자로 바꾸고, 주석에서 Semantic Chunk를 만들고, 접촉 좌표를 찾아 그 주석으로 한국어 답을 만듭니다. 답에는 화면에서 강조할 수 있도록 영역 다각형이 포함됩니다. 격자는 각 칸이 어느 영역인지 기록해서, 나중에 만들 촉각 그래픽이 같은 ID와 맞도록 하기 위한 것입니다.

## 바로 실행하기

저장소 루트에서 Python 3.10 이상이 필요합니다.

영역 ID 격자와 Semantic Chunk를 만들어 `output/demo-map.json`에 저장합니다.

```powershell
python -m tacgen.cli examples/artwork.json --out output/demo-map.json
```

작품 위 한 점을 지정하고 질문합니다. 좌표는 `[0, 1]`로 정규화되어 있고, 원점은 왼쪽 위입니다.

```powershell
python -m tacgen.cli examples/artwork.json --point 0.5 0.6 --question "인물은 어디에 있나요?"
```

테스트를 실행합니다.

```powershell
python -m unittest discover -s tests -v
```

## 결과를 읽는 법

- 파일에는 영역 ID로 채운 60 × 40 격자가 있습니다. `0`은 배경입니다. 이것은 촉각 그래픽이 아닙니다.
- 점을 지정하면 그 위치의 영역을 설명하고, 화면에서 강조할 수 있도록 다각형을 함께 돌려줍니다.
- SAM 3가 만든 영역은 아직 검토되지 않은 후보입니다 (`approval: "pending"`).
- `left_of`, `above` 같은 위치 관계는 질문이 관계에 대해 물을 때만 답에 들어갑니다.

## 이 버전이 하지 않는 일

- 촉각 그래픽을 만들지 않습니다. 윤곽 선화, SVG, 흑백 래스터, 촉각 디스플레이용 이미지는 아직 계획 단계입니다.
- `examples/`의 데모 주석은 합성 데이터입니다.
- SAM 3 결과는 프롬프트로 만든 후보로 저장됩니다. 모델 패키지와 체크포인트는 저장소에 포함되어 있지 않습니다.
- 답변은 주석과 한국어 템플릿으로 만듭니다. 이 경로에서는 LLM을 호출하지 않습니다.

제안서와의 대응, 데이터 계약, 로드맵, 평가 계획은 [docs/PROTOTYPE_PLAN.md](docs/PROTOTYPE_PLAN.md)에 있습니다.

## 로컬 웹 앱

이미 만들어 둔 SAM 3 결과로 《해바라기》와 《침실》을 보여 주는 로컬 앱입니다. 작품을 고른 뒤 그림의 한 곳이나 목록의 영역을 누르고 질문하면, 저장된 JSON을 기준으로 답과 영역 강조가 나옵니다. 업로드한 이미지를 새로 분할하려면 공식 `sam3` 패키지가 필요한데, 이 앱은 그 패키지 없이 기존 결과만 사용합니다.

```powershell
python scripts/web_app.py
```

브라우저에서 [http://127.0.0.1:8765](http://127.0.0.1:8765)를 엽니다. 서버는 이 컴퓨터(localhost)에서만 요청을 받습니다.

## SAM 3로 새 작품 나누기

SAM 3는 텍스트 프롬프트로 맞는 영역을 찾아 `artwork.json`에 저장합니다. 이때 승인 상태는 `pending`이고, 바이너리 마스크와 검토용 오버레이도 함께 나옵니다. 체크포인트는 Hugging Face 접근 승인이 필요하므로, 실행 전에 권한을 요청하고 로그인해 두세요.

Python 3.12 이상, 맞는 PyTorch 빌드, 공식 SAM 3 패키지, OpenCV가 있는 별도 환경을 씁니다.

```powershell
conda create -n tacgen-sam3 python=3.12
conda activate tacgen-sam3
python -m pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -U opencv-python-headless pillow numpy
hf auth login
```

프롬프트 하나는 `영문 설명|한국어 이름|우선순위`입니다. 개념이 여러 개면 `--prompt`를 반복합니다.

```powershell
python scripts/segment_sam3.py --image data/sunflower.jpeg --output data/artwork.json --title "해바라기" --artist "빈센트 반 고흐" --prompt "sunflower head|해바라기 꽃송이|5" --prompt "vase|꽃병|3"
```

생성된 `<이미지 파일 이름>_sam3_overlay.png`를 본 다음, 승인하기 전에 후보를 합치거나 이름을 바꾸거나 버리세요.

같은 프롬프트를 JSON 파일로 둘 수도 있습니다.

```json
{
  "prompts": [
    {"text": "sunflower head", "label_ko": "해바라기 꽃송이", "tactile_priority": 5}
  ]
}
```

```powershell
python scripts/segment_sam3.py --image data/sunflower.jpeg --output data/artwork.json --prompts-json data/sunflower.prompts.json
```

프롬프트는 하나 이상 있어야 합니다. `--score-threshold`(기본값 `0.25`)와 `--min-area-pixels`(기본값 `32`)로 점수가 낮거나 너무 작은 마스크를 걸러 냅니다. 마스크에서 계산한 관계 후보(`left_of`, `above`, `overlaps`, `contains`와 나머지 방향)도 각 영역에 붙습니다. 이것도 `approval: "pending"`이므로, 주석으로 쓰기 전에 검토가 필요합니다.
