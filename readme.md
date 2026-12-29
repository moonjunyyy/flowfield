# flowfield

유체를 **평균 유속 u 와 열텐서 Θ 가 서로 주고받는 장**으로 놓고, 주기 상자(한 변 2π) 안에서 푸는 프로그램이다. Θ 는 그 자리 속도들의 분산이다. 밀도는 그대로(비압축)이고 점성은 식에 없다. 나비에–스토크스는 τ → 0 의 극한으로 나오며, 같은 상자에서 나란히 풀어 견줄 수 있다.

계산은 C++(푸리에 급수, 벡터 명령어)로 하고, 창은 GTK 4 / OpenGL 이다. 창 없이 그림(PNG)과 시간에 따른 표(CSV)만 낼 수도 있다.

## 방정식

    ∂t u + ∇·(u u) = −∇p − ∇·Θ + 구동                                   ∇·u = 0
    ∂t Θ + ∇·(u Θ) = −LΘ − ΘLᵀ − (Θ − 둥근 부분)/τ − D[Θ]          L_ij = ∂_j u_i

- Θ 를 대각합으로 줄이지 않는다. 찌그러진 부분이 흐름을 밀고, 흐름이 Θ 를 찌그러뜨린다.
- τ 는 Θ 가 둥글어지는 시간이다. τ → 0 이면 찌그러진 부분이 변형률에 묶여 나비에–스토크스(점성 = 열·τ)가 된다. 그 식은 `--equation newton` 으로 푼다.
- D 는 속도 분포를 2차(Θ)에서 자른 끝이 정보를 되튕기지 않게 하는 항이다. 자리마다의 Θ 로 정한다: D = 2A/(1/τ + √(3A)), A = −∇·(Θ(x)∇). Θ 가 어디나 같으면 파수 k 에서 비율 2h/(1/τ + √(3h)), h = k·Θk 가 된다. A 는 평균에서 아무것도 덜지 않으므로 에너지가 닫히고, 양의 무게로 섞기만 하므로 Θ 는 분산으로 남는다. 끄려면 `--no-cut`.
- 절단 차수를 고를 수 있다(`--order`). 2 는 Θ 까지, 3 은 열의 흐름(3차 누적량)까지, 4 는 그 다음까지 따라간다. 자른 끝의 D 는 남긴 마지막 차수 N+1 에서 D = (N+1)A/(1/τ + √((N+2)A)) 로 선다(`csrc/ladder.h`).
- 놓인 것(벽, 바람, 열원)은 그 자리의 속도들을 비율 r 로 평균 v 의 둥근 분포로 바꾼다: ∂t u 에 −r(u−v), ∂t Θ 에 −r(Θ−h) + r(u−v)(u−v)ᵀ. 열을 주지 않은 벽은 빼앗은 운동을 그대로 열로 돌려놓으므로, 벽이 있어도 에너지가 닫힌다.
- 열을 가둬 두면(기본) 운동과 열의 합은 정확히 보존되고, 정보량 ½ log det Θ 는 늘기만 한다. `--bath` 는 열을 밖에서 붙들어 둔다.

## 필요한 것

- Python 3.13 이상. free-threaded(3.13t, 3.14t)를 권한다. GIL 있는 것으로도 돈다.
- C++20 컴파일러와 CMake 3.18 이상. C++ 부분은 처음 import 할 때 한 번 빌드된다.
- 창을 띄우려면 시스템의 GTK 4 개발 패키지(4.10 이상): `libgtk-4-dev`(Debian · Ubuntu), `gtk4-devel`(Fedora), `brew install gtk4`(macOS). 없으면 `--picture` 와 `--table` 만 된다.
- 그림(`--picture`)은 창이 없어도 OpenGL 로 그린다. Linux 에서는 EGL 이나 GL 라이브러리가 있어야 한다: `libegl1`(Debian · Ubuntu), `mesa-libEGL`(Fedora). macOS 는 시스템의 것을 쓴다.
- [m00nny_utils](https://github.com/moonjunyyy/m00nny_utils) 가 창, 그림, 빌드를 맡는다. 의존성으로 적혀 있어 GitHub 에서 함께 받아진다.

## 설치

```sh
git clone https://github.com/moonjunyyy/fluidflow
cd fluidflow
uv sync --python 3.14t
```

uv 가 없으면:

```sh
python3.14t -m venv .venv && . .venv/bin/activate
pip install -e .
```

## 실행

```sh
uv run python -m flowfield                     # 창
uv run python -m flowfield --scene scenes/wing.txt --show speed
uv run python -m flowfield --dimensions 3 --grid 64 --start random --until 5 --picture a.png --table a.csv     # 창 없이
uv run python -m flowfield --help              # 모든 설정과 기본값
```

### 창

- **시작**: 그림을 누르면 그 장면이 처음부터 돈다. **보기**: 무엇을 색으로 볼지. 색의 뜻과 값은 그림 오른쪽 위 막대에 있고, 검은 꼬리는 유체를 따라가는 알갱이다.
- **그림 위에 그리기**: 도구를 고르고 그림 위에서 끈다. 선·공·상자는 벽, 밀기는 끈 쪽으로 미는 자리, 데우기는 뜨거운 자리, 지우기는 누른 자리의 것을 지운다. 흐름은 멈추지 않고 이어진다.
- **장면**: 지금 놓인 것이 모두 글로 적혀 있다. 그린 것도, 끌어다 놓은 파일도 여기 한 줄로 들어온다. 고치고 Ctrl+Enter. 틀린 줄은 아래에 몇 번째 줄인지 나온다.
- 그림(PNG, JPG ..), SVG, STL, OBJ, 장면 파일은 창에 끌어다 놓거나 `파일 ..` 로 연다.
- 아래 곡선은 운동 에너지와, 처음보다 늘어난 열과, 둘의 합이다. 밖에서 아무것도 하지 않으면 합은 평평하다.
- 접힌 `⋯` 안에 격자, 차원, 절단 차수, 방정식 같은 나머지가 있다. 말은 시스템 언어를 따른다(`FLOWFIELD_LANG=ko` 또는 `en`).

### 장면

한 줄에 하나씩 적는다. `#` 뒤는 설명이다. 길이는 상자 한 변이 2π(6.28)이고, `50%` 처럼 상자에 대한 비율로 적어도 된다. 예는 `scenes/` 에 있다.

```
wind 1 0                                          # 바람: 한쪽 끝에서 이 속도로 불어 넣는다
wall circle at 25% 50% size 0.8                   # 벽
wall box at 3 3 size 2 0.3 turn 30 turning 1      # 30도 돌려 놓고, 단위 시간에 1 라디안씩 돈다
wall line from 1 1 to 2 4 width 0.2
wall polygon points 1,1 3,1 2,2
wall where abs(y - pi) > 1.5 + 0.5*cos(x)         # 식으로: x, y, z, 비교, and / or, sin exp sqrt ..
wall picture "wing.svg" at 35% 50% size 2 turn -12        # 그림의 어두운 곳, SVG 의 채운 곳
wall model "body.stl" at 50% 50% 50% size 2       # STL, OBJ (파일의 z 가 위로 간다). 2차원에서는 가운데를 자른 단면
wall drawing "views.svg" at 50% 50% 50% size 2    # 투사도 한 장: 아래 왼쪽 정면, 그 위 윗면, 오른쪽 측면
wall drawing front "a.png" side "b.png" top "c.png" at 50% 50% 50% size 2
flow 0 1 circle at 4 1 size 0.5                   # 그 속도로 미는 자리
heat 2 circle at 4 4 size 0.5                     # 그 열로 데우는 자리
start random                                      # 처음 속도: still, layers, random, taylor-green
u = sin(x) * cos(y)                               # 또는 식으로 (v =, w =, heat = 도)
tau 0.05                                          # 설정도 이름 그대로
```

- 모양: `circle`, `ball`, `box`, `line`, `polygon`, `where`, `picture`, `model`, `drawing`. 앞에 `outside` 를 붙이면 그 바깥이다(`wall outside circle ..` 은 둥근 통).
- 붙일 수 있는 것: `at`, `size`(너비 [높이 [깊이]]), `turn`(도), `moving`(속도), `turning`(라디안), `sliding`(제자리에서 겉면만 흐른다), `heat`(벽의 열. 없으면 열을 가둔다).
- 3차원에서 납작한 모양은 깊이를 주지 않으면 z 로 끝까지 뚫고 간다. `ball` 은 공이다.
- 투사도는 윤곽선만 있어도 속을 채워 읽는다. 세 그림자에 모두 드는 곳이 몸체가 되므로, 어느 그림자에도 드러나지 않는 오목한 곳은 메워진다.

### 설정

설정은 모두 명령줄에도 같은 이름으로 있다. `--scene 파일` 로 장면을 준다.

| 설정 | 기본 | 뜻 |
|---|---|---|
| `--dimensions` | 2 | 상자와 속도의 차원(2, 3) |
| `--scene` | | 장면 파일, 또는 장면의 글 |
| `--example` | own | 처음에 고르는 장면: `ball`, `pipe`, `paddle`, `heater`, `layers`, `random`, `vortices` |
| `--grid` | 128 | 한 변의 자리 수 |
| `--equation` | field | `field`: 유속과 열텐서, `newton`: 점성이 열·τ 인 나비에–스토크스 |
| `--start` | layers | 처음 속도(제곱평균 1): `layers`, `random`, `taylor-green`, `still` |
| `--order` | 2 | 속도 분포를 몇 차 누적량까지 따라갈지(2, 3, 4) |
| `--tau` | 0.05 | Θ 가 둥글어지는 시간 |
| `--heat` | 1.0 | 처음 열(한 방향 속도의 분산) |
| `--bath` / `--no-bath` | 끔 | 열을 밖에서 붙든다. 끄면 열이 유체 안에 남고 에너지가 보존된다 |
| `--cut` / `--no-cut` | 켬 | D 를 넣는다 |
| `--close` | 3e-3 | D 를 그 크기의 이만큼까지 맞춘다 |
| `--power` | 0 | 가장 넓은 운동에 단위 시간마다 주는 에너지(구동) |
| `--seed` | 1 | `random` 시작의 난수 |
| `--until` | 10 | 멈추는 시각 |
| `--show` | spin | `spin`: 와도, `speed`: 빠르기, `warmth`: 열, `lopsided`: Θ 가 둥근 데서 벗어난 정도, `trade`: 운동이 열에 주는 양(음수면 되돌려 받는 자리) |
| `--picture`, `--table`, `--pixels` | | 창 없이 마지막 단면을 PNG 로, 시간에 따른 값을 CSV 로; 그림의 크기 |

계산은 프로세서의 1/4 만 쓴다. 바꾸려면 `FLOWFIELD_WORKERS=8` 처럼 준다.

### 파이썬에서

```python
from flowfield.fluid import Fluid, Settings

f = Fluid(Settings(dimensions=3, grid=64, start="random", tau=0.2))     # u= 와 theta= 로 아무 시작이나 준다
f.advance(5.0)
u, gradient, theta = f.fields()      # u[i], gradient[i][j] = ∂_j u_i, theta[i][j], 각각 자리마다
```

## 푸는 법과 믿는 근거

- 공간은 푸리에 급수다. 곱이 되접히지 않는 파수(격자의 1/3 아래)만 남긴다. 변환도 직접 짠 C++ 이고 벡터 명령어로 여덟 줄씩 한다.
- 시간은 4차이고, τ 로 둥글어지는 부분은 정확히 적분한다. D 는 따로 떼어 앞뒤로 반씩 e^(−tD) 로 건다(그래서 D 가 있으면 2차). 간격은 알아서 정한다(τ/2 이하).
- e^(−tD) 는 Lanczos 로 구한다: A 를 거듭 걸어 얻은 몇 방향에서 작은 행렬로 푼다.

`uv run pytest` 가 확인하는 것:

- 우변을 numpy 로 따로 쓴 것과의 차이 1e-11(D 가 있으면 Θ 쪽 1e-8)
- 열을 가둬 둘 때 에너지 보존 1e-9, 정보량이 줄지 않음, Θ 가 분산으로 남음
- 시간 4차(D 가 있으면 2차), 작은 파동의 손풀이
- 3차·4차 누적량의 식을 numpy 로 따로 풀어 쓴 것과의 차이 1e-8
- 벽이 있어도 에너지가 닫힘, 도는 벽이 유체를 끌고 감, 바람이 공 옆에서 빨라짐
- 장면의 글, PNG, SVG, STL, OBJ, 투사도가 제 모양과 넓이로 읽힘
- τ → 0 에서 나비에–스토크스와의 차가 τ 에 비례해 줄어듦
- Xvfb 가 있으면 창을 보이지 않는 화면에 띄워 조작해 본다(`FLOWFIELD_SHOTS=폴더` 면 창 그림을 남긴다)

## 결과

스크립트와 원자료는 `studies/` 에 있다.

### 점성을 같게 두고 τ 만 키우기 (`studies/trade.py`, `studies/trade.jsonl`)

구동 난류, 48³, 점성(열·τ = 0.024) 고정, 난수 셋의 평균, t = 6–12, 열은 밖에서 붙든다.

```sh
uv run python studies/trade.py out.jsonl 48 1 2 3
```

| τ | τ·변형률 | 늘어나는 소용돌이 | 눌린 판 | 응력과 변형률의 코사인 | 열이 되돌려 주는 자리 |
|---|---|---|---|---|---|
| 나비에–스토크스 | 0 | 0.306 | 0.394 | 1 | 0 |
| 0.02 | 0.03 | 0.305 | 0.394 | 0.999 | 0 % |
| 0.05 | 0.07 | 0.301 | 0.396 | 0.993 | 0 % |
| 0.1 | 0.14 | 0.292 | 0.404 | 0.975 | 0.00076 % |
| 0.25 | 0.33 | 0.261 | 0.435 | 0.891 | 0.12 % |
| 0.5 | 0.60 | 0.226 | 0.466 | 0.779 | 1.2 % |
| 1.0 | 0.93 | 0.212 | 0.458 | 0.682 | 3.6 % |

이 표는 D 를 상자 평균의 Θ 로 잡았던 첫 판(888f2a8)에서 잰 것이다. 자리마다의 Θ 로 바꾼 지금 판으로 τ = 0.25 를 같은 난수 셋으로 다시 재면 늘어나는 소용돌이 0.261 → 0.266, 코사인 0.891 → 0.898 이다.

### 절단 차수

작은 전단파 하나를, 절단하지 않은 운동론(BGK)의 정확한 해와 견준 가장 큰 차이(파동의 처음 크기에 대한 비). k√열·τ 는 열이 한 번 둥글어지는 동안 파동의 얼마를 가로지르는지다.

| k√열·τ | 나비에–스토크스 | 2차 | 3차 | 4차 |
|---|---|---|---|---|
| 0.3 | 0.071 | 0.011 | 0.0019 | 0.0005 |
| 0.9 | 0.30 | 0.048 | 0.022 | 0.012 |
| 1.8 | 0.51 | 0.074 | 0.046 | 0.030 |

### 열이 되돌려 주는 양 (`studies/back.py`, `studies/back.jsonl`, `studies/wave.py`)

열과 τ 를 따로 움직였다. 40³, t = 6–12. D 없이는 난수 둘, D 가 있으면 난수 하나.

```sh
uv run python studies/back.py out.jsonl 40 1 no-cut 0.4:3 0.4:1      # 열:τ 를 여럿 줄 수 있다; D 를 넣으려면 cut
uv run python studies/wave.py
```

| 열 | τ | D 없이 되돌림 | D 가 있을 때 | 열의 고르지 않음(표준편차/평균) |
|---|---|---|---|---|
| 0.024 | 1 | 터짐 | 0.17 % | 42 % |
| 0.096 | 0.25 | 0.012 % | 0.0015 % | 11 % |
| 0.1 | 1 | 터짐 | 0.02 % | 21 % |
| 0.4 | 0.25 | 1.1e-05 % | 3.6e-06 % | 2.6 % |
| 0.4 | 1 | 0.4 % | 0.0011 % | 5.2 % |
| 0.4 | 3 | 74 % | 0.0012 % | 4.1 % |

되돌림은 거의 다 절단의 끝에서 튕긴 것이다. 전단파 하나에서 절단하지 않은 운동론(BGK)의 되돌림은 0 이고, 절단만 하면 k√열·τ = 8 에서 67 % 까지 돌아온다(`studies/wave.py`).

## 아직 없는 것

- 계산의 대부분이 D 다(A 를 열 번 남짓 거듭 건다; `--close` 로 정밀도를 정한다). 3차원 64³ 은 한 스텝이 0.1초를 넘는다.
- 3차와 4차에서는 Θ 가 어디서나 분산으로 남는다는 보장이 없다. 아닌 자리가 생기면 상태줄에 나온다.
- 2차에서도 성긴 격자에서 벽이 갑자기 움직이기 시작하면 잠깐 그런 자리가 생긴다.
- 2차원에서는 속도도 두 방향뿐이라 열이 둘로 나뉜다.
- 벽은 격자에 번진 것이라 격자 한두 칸보다 얇은 것은 새고, 표면의 얇은 층은 격자만큼만 보인다.
- 상자는 돌아 이어진다. 바람은 나간 것을 들어오는 쪽에서 다시 가지런히 한다.
- 압축과 카드(OpenCL · CUDA) 계산은 없다. DXF, STEP 은 읽지 않는다(SVG, STL 로 내보내면 된다).

## 저장소 구성

| 자리 | 하는 일 |
|---|---|
| `flowfield/fluid.py` | 설정, 시작 상태, 배열; `Fluid` |
| `flowfield/model.py` | 프로그램이 보이는 것: 단면, 시간에 따른 값 |
| `flowfield/gradients.py` | 자리마다 속도 기울기의 꼴과, 거기서 운동과 열이 주고받는 양 |
| `flowfield/scene.py`, `flowfield/files.py` | 장면의 글을 읽고, 그림·SVG·STL·OBJ·투사도를 모양으로 바꾼다 |
| `flowfield/window.py`, `flowfield/glyphs.py`, `flowfield/tracers.py`, `flowfield/words.py` | 창, 작은 그림, 알갱이, 한국어와 영어 |
| `scenes/` | 장면의 예 |
| `flowfield/native.py`, `flowfield/CMakeLists.txt` | C++ 부분을 처음 import 할 때 빌드해 불러온다 |
| `flowfield/csrc/` | 방정식(`flow.h`, `flow.cpp`), 누적량의 사다리(`ladder.*`), 모양의 속(`solid.*`), 여덟 줄씩 하는 변환(`lanes.*`), 파이썬 바인딩(`module.cpp`) |
| `studies/` | 위 결과를 낸 스크립트와 원자료 |
| `tests/` | 시험 |
