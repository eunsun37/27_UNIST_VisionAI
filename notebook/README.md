# UNIST Vision AI Basics — YOLO11 실습 (Jetson + Docker)

**컴퓨터비전 입문 강의자료**와 **YOLO11 실습 노트북 3개**를 함께 제공하는 저장소입니다.

- 강의 파트에서는 "이미지 = 숫자(텐서)"부터 시작해 **CNN → 객체 탐지 → YOLO11**까지 Vision AI의 큰 그림을 잡습니다.
- 실습 파트에서는 Jetson Orin Nano에서
  1. **웹캠 없이 사진으로** YOLO11의 기능(탐지·분할·관절·분류)을 체험하고
  2. **웹캠으로 내 얼굴을 찍어** YOLO11을 추가 학습한 뒤, 사물과 내 얼굴을 동시에 찾고
  3. **AR 버블 팡** 게임으로 관절(Pose) 인식을 몸으로 체험합니다.

실습 환경은 [jckim1201/27_youth_winter](https://github.com/jckim1201/27_youth_winter/tree/main/jetson_docker_env)의 **Jetson Docker 실습 환경**을 그대로 사용합니다.

---

## 📚 Contents

```text
27_UNIST_VisionAI/
├── README.md
├── .gitignore
├── UNIST_VisionAI_Basics_YOLO11_KISTI윤은선.pdf   ← 강의자료 (75쪽)
└── notebooks/
    ├── yolo_basic_no_webcam.ipynb   ← 실습 1: 웹캠 없이 YOLO11 기본 체험
    ├── yolo_webcam_face.ipynb       ← 실습 2: 웹캠 사물 탐지 + 내 얼굴 학습
    └── yolo_bubble_pop.ipynb        ← 실습 3: AR 버블 팡 게임
```

### 강의자료 구성
| 장 | 주제 |
|---|---|
| 1 | Vision AI의 이해: 분류·탐지·분할, 관절·이동 경로 추적 |
| 2 | 디지털 이미지의 이해: 픽셀, 컬러 채널, 신경망 입력 |
| 3 | 이미지 처리와 데이터: 텐서, 정규화, 데이터 증강 |
| 4 | 딥러닝과 이미지 인식: 신경망, 활성화 함수, 경사하강법, CNN, 학습/평가 데이터 |
| 5 | 객체 탐지와 YOLO: YOLO의 원리, 라벨 형식, NMS, 신뢰도 기준과 오탐·누락 |
| 6 | YOLO11 웹캠 실습: Jetson, Docker, 노트북 안내 |

### 실습 노트북
| 순서 | 노트북 | 웹캠 | 학습 | 내용 | 시간(대략) |
|---|---|---|---|---|---|
| 1 | `yolo_basic_no_webcam.ipynb` | ✕ | ✕ | 사진으로 **Detect / Segment / Pose / Classify** 체험, 확신도(conf) 비교, AI 속이기, GPU vs CPU 속도 | 30분 |
| 2 | `yolo_webcam_face.ipynb` | ○ | **○** | 웹캠 사물 탐지 → **내 얼굴 촬영·학습** → 사물 + 얼굴 동시 탐지 | 60~90분 |
| 3 | `yolo_bubble_pop.ipynb` | ○ | ✕ | 손으로 버블을 터뜨리는 **AR 게임** (상반신만 보이면 됨, 2~3명 대결) | 20~30분 |

추천 순서는 **1 → 2 → 3**입니다. 1번은 웹캠이 없어도 할 수 있어서 수업 시작이나 장비 준비 중에 하기 좋습니다.

---

## 🧭 전체 흐름

```text
[내 PC] ──USB-C / ssh──▶ [Jetson Orin Nano]
                              │
                              ├─ ① Docker 실습 환경 준비 (jckim1201/27_youth_winter)
                              │      └─ jetson-lab 컨테이너: PyTorch(GPU) + YOLO11 + OpenCV + JupyterLab
                              │
                              ├─ ② 이 저장소를 workspace 폴더에 내려받기
                              │      ~/27_youth_winter/jetson_docker_env/workspace/27_UNIST_VisionAI/
                              │
                              └─ ③ 브라우저로 JupyterLab 접속 → notebooks/ 폴더의 노트북 실행
```

`workspace` 폴더는 컨테이너 안의 `/workspace`와 연결되어 있어서, 여기에 넣은 파일이 JupyterLab에 바로 보이고 컨테이너를 꺼도 지워지지 않습니다.

---

## 🧰 준비물

| 항목 | 내용 |
|---|---|
| 보드 | Jetson Orin Nano / Orin NX / AGX Orin |
| JetPack | **6.x (L4T R36)** — 확인: `cat /etc/nv_tegra_release` → `R36` |
| 웹캠 | USB 웹캠 (실습은 Logitech C270 기준). 실습 1은 웹캠 없이도 가능 |
| 연결 | PC와 Jetson을 **데이터 전송용** USB-C 케이블로 연결, 또는 Jetson에 모니터·키보드 연결 |
| 저장 공간 | 20GB 이상 여유 (Docker 이미지가 수 GB) |
| 인터넷 | 처음 설치할 때 필요 (Docker 이미지, YOLO 모델 다운로드) |

---

## 🚀 Setup

### 0) Jetson 접속

**방법 A — PC에서 원격 접속 (USB-C 연결)**
```bash
ssh jetson@192.168.55.1        # ID: jetson / PW: jetson
```
- `192.168.55.1`은 USB-C로 연결했을 때 Jetson이 자동으로 갖는 **Jetson 자신의 주소**입니다.
- 비밀번호는 입력해도 화면에 보이지 않는 게 정상입니다.
- `ping 192.168.55.1`이 안 되면 케이블이 **충전 전용**이 아닌지, Jetson이 완전히 부팅됐는지(1~2분) 확인하세요.

**방법 B — Jetson에 모니터·키보드를 연결한 경우**
ssh는 필요 없습니다. Jetson 화면에서 터미널(`Ctrl + Alt + T`)을 열고 다음 단계로 가세요.

### 1) Docker 실습 환경 준비 (Jetson마다 처음 한 번)

```bash
cd ~
git clone https://github.com/jckim1201/27_youth_winter.git
cd ~/27_youth_winter/jetson_docker_env
sudo bash setup_docker.sh
```
- Docker와 NVIDIA Container Toolkit을 설치하고 GPU를 쓸 수 있게 설정합니다.
- 끝나면 **로그아웃했다가 다시 로그인**하세요. (ssh라면 `exit` 후 다시 `ssh`) — docker 권한이 적용됩니다.

### 2) 실습 컨테이너 켜기

```bash
cd ~/27_youth_winter/jetson_docker_env
bash run.sh up
bash run.sh check        # PyTorch GPU ✅, 웹캠 ✅ 확인
```
- 처음에는 Docker 이미지(약 7.6GB)를 내려받느라 **30분~1시간** 걸릴 수 있습니다. 터미널을 닫지 마세요.
- 한 번 켜 두면 **Jetson을 재부팅해도 자동으로 다시 켜집니다.** 다음부터는 3) 또는 4)로 바로 가면 됩니다.
- 켜져 있는지 확인: `docker ps` → `jetson-lab`이 `Up`이면 OK

### 3) 실습 파일을 workspace로 내려받기

```bash
cd ~/27_youth_winter/jetson_docker_env/workspace
git clone https://github.com/eunsun37/27_UNIST_VisionAI.git
```
JupyterLab 왼쪽 파일 목록에 **`27_UNIST_VisionAI`** 폴더가 생기고, 그 안의 **`notebooks`** 폴더에 실습 노트북 3개가 있습니다.

> 실습 중 찍은 사진·학습 결과·게임 기록은 **`notebooks` 폴더 안**에 저장됩니다. (아래 [실습 후 정리](#-실습-후-정리) 참고)

### 4) JupyterLab 접속

| 어디서 | 주소 |
|---|---|
| Jetson 화면에서 | `http://localhost:8888/lab?token=jetson` |
| USB-C로 연결된 PC에서 | `http://192.168.55.1:8888/lab?token=jetson` |

- 접속 암호를 바꾸려면 2)에서 `export JUPYTER_TOKEN=원하는암호` 후 `bash run.sh up`
- Jetson은 메모리가 넉넉하지 않아서, 가능하면 **PC 브라우저로 접속**하는 게 더 안정적입니다.

---

## 📒 노트북 실행 안내

`27_UNIST_VisionAI/notebooks/`에서 노트북을 열고 **위에서부터 순서대로** 실행합니다.

> **노트북은 한 번에 하나만 실행하세요.** 웹캠과 GPU 메모리는 함께 쓸 수 없습니다. 다른 노트북으로 넘어가기 전에 **마지막 정리 셀을 실행**하거나 **Kernel → Shut Down Kernel** 하세요.

### 실습 1. `yolo_basic_no_webcam.ipynb` — 웹캠 없이 YOLO11 기본 체험

| 셀 | 내용 |
|---|---|
| ①~③ | 환경 확인, 그리기 도구, 사진 준비 (ultralytics에 들어 있는 버스 예시 사진) |
| ④ ⑤ | 물체 찾기(**Detect**), YOLO가 아는 물체 80가지 |
| ⑥ | 확신도(conf) 0.05 / 0.25 / 0.5 / 0.8 비교 |
| ⑦ ⑧ ⑨ | 모양대로 오려내기(**Segment**) + 배경 지우기, 관절 17개(**Pose**), 사진 분류(**Classify**, Top-5) |
| ⑩ | **AI 속이기 챌린지**: 뒤집기, 어둡게, 흐리게, 노이즈, 가리기 … |
| ⑪ | **GPU vs CPU 속도 대결** |

- **내 사진으로 해 보기**: `notebooks/my_images` 폴더(③에서 자동 생성)에 사진을 끌어다 놓고 ③부터 다시 실행
- 모델(`yolo11n.pt`, `-seg`, `-pose`, `-cls`)은 처음 쓸 때 자동으로 내려받습니다 (각 3~6MB, 인터넷 필요)

### 실습 2. `yolo_webcam_face.ipynb` — 웹캠 사물 탐지 + 내 얼굴 학습

| Part | 셀 | 내용 |
|---|---|---|
| 준비 | 첫 셀 | `%pip install matplotlib` (Docker 환경에 없어서 추가, torch·OpenCV는 건드리지 않음) |
| **A. 기본 모델로 물체 탐지** | ①~⑥ | 환경 확인 → **웹캠 자동 찾기(②-0)** → 사진 한 장 탐지 → 실시간 탐지 → 웹캠 해제 |
| **B. 얼굴 데이터 수집과 학습** | ⑦~⑭ | 촬영 설정 → 얼굴 자동 검출 → **라운드별 촬영** → 사진 확인 → 배경 사진 → 데이터셋 → **학습** → 결과 확인 |
| **C. 두 모델로 동시 탐지** | ⑮~⑰ | 기본 모델(사물 80가지) + 얼굴 모델 동시 실행 → 정확도 높이기 → 정리 |

- **②-0**이 연결된 웹캠을 자동으로 찾아 `CAM_ID`를 정합니다. 컴퓨터마다 웹캠 번호가 달라도 그대로 동작합니다.
- **⑨ 촬영**: 실행하면 **이름**을 묻습니다 (영문·숫자·`_`만). 라운드마다 **Enter → 3초 카운트다운 → 연속 촬영**입니다. 라운드 사이에 표정·각도·조명을 바꾸세요. 끝내려면 `q`.
- **여러 사람 학습**: 다음 사람이 앉고 ⑨를 다시 실행해 다른 이름을 입력하세요. 사람마다 `faces_raw/이름/` 폴더가 생기고 **폴더 이름이 곧 클래스 이름**이 됩니다. ⑪ → ⑫ → ⑬은 마지막에 한 번만 실행하면 됩니다.
- **⑬ 학습**: 처음엔 `EPOCHS = 5`로 빠르게 확인하고, 결과가 괜찮으면 30~50으로 늘리세요.
- **⑮**: 사물(얇은 회색 박스)과 학습한 얼굴(굵은 색 박스)이 함께 표시됩니다. 끝날 때 웹캠을 자동으로 닫으므로 **몇 번이고 다시 실행**해도 됩니다.

#### ⚠️ 꼭 알아두실 점
- **kim 한 사람만 학습하면 다른 사람 얼굴도 kim으로 잡힐 수 있습니다.** 모델이 "얼굴이면 kim"으로 배우기 때문입니다. 친구나 동료 1~2명을 `PERSON_NAME`만 바꿔서 같이 찍어 두면 사람끼리 구분하는 법을 배워서 훨씬 정확해집니다. 다른 사람을 찍을 때는 본인 동의를 받으세요.
- 자동 라벨링에 쓰는 얼굴 검출기는 **정면 얼굴 위주**라, 고개를 많이 돌린 사진은 저장되지 않을 수 있습니다.
- 사진은 총 **100~200장**을 추천합니다. 예를 들어 10장 × 15라운드로 찍고, 밝은 곳과 어두운 곳, 안경 쓴 얼굴과 벗은 얼굴을 섞어 주세요.

#### 📈 학습 결과 읽는 법 (⑬·⑭)
| 값 | 뜻 | 좋은 방향 |
|---|---|---|
| `box_loss` | 박스 위치·크기 오차 | epoch마다 **줄어들기** |
| `cls_loss` | 이름(클래스) 오차 — 여러 사람을 학습할수록 의미가 커짐 | 줄어들기 |
| `dfl_loss` | 박스 테두리 정밀도 오차 | 줄어들기 |
| `P` (정밀도) | "kim이다"라고 한 것 중 진짜 kim 비율 — 낮으면 **오탐** 많음 | 1에 가깝게 |
| `R` (재현율) | 실제 얼굴 중 찾아낸 비율 — 낮으면 **누락** 많음 | 1에 가깝게 |
| `mAP50` | 종합 점수 (0.9 이상 아주 좋음, 0.7~0.9 쓸 만함) | 1에 가깝게 |

- loss가 **아직 줄어드는 중에 끝났다면** → `EPOCHS`를 늘리세요.
- train loss는 줄고 **val loss가 다시 오르면** 과적합 → 사진을 더 다양하게 찍고, 배경 사진(⑪)을 늘리세요.

### 실습 3. `yolo_bubble_pop.ipynb` — AR 버블 팡

| 셀 | 내용 |
|---|---|
| ①~④ | 환경 확인, 웹캠 자동 찾기, 그리기 도구, 포즈 모델 (④-2: TensorRT로 2~3배 빠르게, 선택) |
| ⑤ | AI가 **손 위치**를 찾는 모습 체험 (15초) |
| ⑥ ⑦ | 게임 설정 → **게임 시작 (30초)** |
| ⑧ | **명예의 전당**: 이름을 입력하면 순위표에 저장 (`bubble_scores.json`) |

- 🔵 파란 버블 **+1**, 🟡 황금 버블 **+3**, ⚫ 폭탄 **−3** (피하세요!)
- 카메라 앞 **1~2m**에서 **상반신만 보이면** 됩니다. 2~3명이 나란히 서면 사람마다 점수가 따로 붙습니다.
- 팔을 크게 휘두르니 옆 사람과 **팔 길이 이상** 떨어져 서세요.
- 버블이 잘 안 터지면 ⑤의 `HAND_R`(손 크기)을 45~50으로 키우세요.

---

## 🛠 Troubleshooting

| 증상 | 원인 | 해결 |
|---|---|---|
| 웹캠 찾기에서 카메라가 전부 `open 실패` | 다른 노트북·프로그램이 웹캠을 사용 중 | JupyterLab 왼쪽 **■ Running 탭에서 다른 커널 모두 Shut Down**. Jetson 터미널에서 `sudo fuser -v /dev/video*`로 확인, `sudo fuser -k /dev/video*`로 강제 해제 |
| `video1`만 `open 실패` | 웹캠의 메타데이터 장치 | **정상**입니다 (영상은 `video0`) |
| 셀을 다시 실행하면 "웹캠을 열 수 없습니다" | 이전 셀이 웹캠을 닫지 않음 | 노트북에서 `release_camera()` 실행 후 다시. 또는 Kernel → Restart Kernel |
| `NVML_SUCCESS == r INTERNAL ASSERT FAILED` / `CUBLAS_STATUS_ALLOC_FAILED` | **메모리 부족** (Jetson은 CPU·GPU가 메모리를 함께 씀) | 다른 커널 모두 종료 → **Kernel → Restart Kernel**. 실습 2의 학습이라면 ⑬만 다시 실행, 그래도 나면 `BATCH = 2`, `IMGSZ = 320`. Jetson 브라우저 대신 **PC 브라우저**로 접속 |
| `No module named 'matplotlib'` | 실습 2의 첫 셀을 건너뜀 | 첫 셀 `%pip install matplotlib` 실행 (실습 1·3은 matplotlib 없이 동작) |
| `cv2 has no attribute CascadeClassifier` | OpenCV 구성에 얼굴 검출 모듈 없음 | 실습 2의 ⑧이 자동으로 **YOLO11 포즈 모델**로 바꿔 줍니다 (`FACE_METHOD = 'auto'`) |
| 게임·실시간 화면이 느림 | 처리 속도 부족 | 실습 3의 ④에서 `IMGSZ = 480`, 또는 ④-2에서 TensorRT 변환 |
| `setup_docker.sh`에서 `dpkg was interrupted` | 예전 설치가 중간에 멈춤 | `sudo dpkg --configure -a` 후 다시 `sudo bash setup_docker.sh` |
| 브라우저 접속 안 됨 | 컨테이너가 꺼져 있음 | `docker ps`로 확인 → `cd ~/27_youth_winter/jetson_docker_env && bash run.sh up` |
| 파일 삭제·`git pull` 때 권한 오류 | 컨테이너가 만든 파일은 root 소유 | `sudo chown -R $USER:$USER ~/27_youth_winter/jetson_docker_env/workspace` |

> **컨테이너 안에서 `pip install torch`나 `pip install opencv-python`은 하지 마세요.** GPU 버전이 일반 버전으로 바뀔 수 있습니다. 다른 패키지(`matplotlib` 등)는 `%pip install`로 추가해도 됩니다.

---

## 🔄 실습 파일 업데이트

저장소가 업데이트되면:
```bash
cd ~/27_youth_winter/jetson_docker_env/workspace/27_UNIST_VisionAI
git pull
```
노트북을 실행해서 바뀐 내용 때문에 `git pull`이 거부되면, 새 폴더로 받는 게 가장 간단합니다.
```bash
cd ~/27_youth_winter/jetson_docker_env/workspace
git clone https://github.com/eunsun37/27_UNIST_VisionAI.git 27_UNIST_VisionAI_new
```

---

## 🧹 실습 후 정리

실습하면서 `notebooks/` 폴더 안에 아래 파일이 생깁니다.

```text
notebooks/
├── (노트북 3개)
├── my_images/          ← 실습 1: 내가 넣은 사진
├── faces_raw/          ← 실습 2: 사람별 얼굴 사진 + 박스 (개인정보)
├── faces_negative/     ← 실습 2: 배경 사진
├── faces_dataset/      ← 실습 2: 학습용으로 나눈 사진·라벨 (개인정보)
├── runs_faces/         ← 실습 2: 학습 결과 (best.pt, 그래프)
├── bubble_scores.json  ← 실습 3: 명예의 전당 (이름·점수)
├── yolo11n*.pt         ← 자동 다운로드된 모델
└── haarcascade_frontalface_default.xml
```

1. 노트북의 마지막 정리 셀을 실행하거나 **Kernel → Shut Down Kernel**
2. **얼굴 사진과 이름은 개인정보입니다.** 수업이 끝나면 지워 주세요.
   ```bash
   cd ~/27_youth_winter/jetson_docker_env/workspace/27_UNIST_VisionAI/notebooks
   sudo rm -rf faces_raw faces_negative faces_dataset runs_faces my_images bubble_scores.json
   ```
3. 사진·학습 결과·게임 기록을 **GitHub 등에 올리지 마세요.** (이 저장소의 `.gitignore`가 위 파일들을 제외합니다)

---

## 📝 License / Notice

- 강의자료와 노트북은 교육 목적 사용을 전제로 합니다.
- 얼굴 촬영은 **본인 동의**를 받은 사람만 진행하고, 수업 후 데이터를 삭제하세요.
- Docker 실습 환경은 [jckim1201/27_youth_winter](https://github.com/jckim1201/27_youth_winter)를 따릅니다. YOLO11은 [Ultralytics](https://github.com/ultralytics/ultralytics)의 라이선스(AGPL-3.0)를 따릅니다.
