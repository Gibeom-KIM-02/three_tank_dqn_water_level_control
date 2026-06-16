# 물탱크 수위 제어 RL 코드 설명서

이 문서는 `RL_code` 폴더의 강화학습 기반 물탱크 수위 제어 코드를 설명하기 위한 제출용 정리본이다. 핵심 목표는 단일 실행 경로에 맞춘 제어가 아니라, 수집 데이터에서 물탱크 동역학을 학습하고, 그 학습된 동역학 위에서 DQN controller를 훈련한 뒤, 여러 target/초기 수위/held-out model에서 정책이 안정적으로 동작하는지 검증하는 것이다.

프로젝트 폴더:

```text
.\RL_code
```

## 1. 전체 설계 요약

이 코드는 크게 네 단계로 구성된다.

```text
data/*.csv, *.xlsx
        |
        v
pump_data.py
  - 여러 trial 파일 자동 로드
  - valid row 필터링
  - 0.5 s 로그를 3 s control step으로 변환
  - h/u lag feature 생성
        |
        v
dynamics_model.py + train_dynamics_model.py
  - LASSO 기반 pump dynamics model 학습
  - h_next를 직접 맞추기보다 delta_h = h_next - h를 예측
  - pump_dynamics_model.npz 저장
  - leave-one-batch-out model도 저장
        |
        v
pump_env.py + dqn_agent.py + train_dqn_controller.py
  - 학습된 dynamics model을 simulator처럼 사용
  - DQN이 3초마다 pump action u를 선택하도록 학습
  - dqn_controller.pth 저장
        |
        v
evaluate_dqn_controller.py / evaluate_global_controller.py / run_real_dqn_controller.py
  - 공식 scenario 및 random target 기준 평가
  - global grid + holdout dynamics 검증
  - 실제 카메라/펌프 하드웨어 제어 실행
```

중요한 점은 `run_real_dqn_controller.py`를 제외하면 실제 물탱크를 직접 움직이는 것이 아니라, 먼저 데이터로 학습한 dynamics model 위에서 DQN을 훈련하고 평가한다는 점이다. 실제 테스트에서는 dynamics model이 다음 수위를 만들어내지 않고, 카메라가 읽은 현재 수위가 next observation 역할을 한다.

## 2. 파일 구성과 역할

### `settings.py`

공통 설정을 모아둔 파일이다. 코드 전체에서 같은 값을 쓰도록 `DynamicsConfig`, `ControllerConfig` 두 dataclass로 나누었다.

`DynamicsConfig`에는 다음 값들이 들어간다.

- 데이터 위치: `data`
- dynamics model 저장 파일: `pump_dynamics_model.npz`
- control period: `3.0 s`
- pump action lag 개수: `8`
- h lag 개수: `3`
- tank height: `8.0 cm`
- coverage 분석용 h bin
- action range: `8..14`

`ControllerConfig`에는 DQN 관련 값들이 들어간다.

- discount factor `gamma = 0.99`
- learning rate `3e-4`
- hidden layer size `128`
- replay buffer size `50000`
- batch size `128`
- target network update 주기 `500`
- epsilon-greedy: `1.0 -> 0.05`, decay `0.992`
- 기본 episode 수 `800`
- episode 길이 `400 step`
- action range `8..14`
- 학습 episode 비율:
  - 50% final scenario
  - 30% random setpoint
  - 20% recovery scenario

설정을 한 파일에 모은 이유는, state dimension이나 action range가 바뀌면 dynamics, environment, DQN checkpoint가 함께 영향을 받기 때문이다. 예를 들어 action을 `8..12`에서 `8..14`로 바꾸면, DQN output dimension도 같이 바뀌어야 한다.

### `pump_data.py`

데이터 로딩과 feature 생성을 담당한다.

기존에는 손으로 Excel 파일을 합쳐서 `pump_data.xlsx`를 만들었지만, 현재 구조는 `data` 폴더 안의 `.csv`, `.xlsx`, `.xls` 파일을 자동으로 읽는다. 각 파일은 하나의 trial/batch로 취급된다. 이 방식의 장점은 다음과 같다.

- trial을 추가할 때마다 Excel을 수동으로 합칠 필요가 없다.
- batch 단위 holdout validation을 할 수 있다.
- 특정 trial에서 모델이 무너지는지 확인할 수 있다.

전처리 흐름은 다음과 같다.

1. `valid` column이 있으면 `valid == 1`인 row만 사용한다.
2. column 이름을 통일한다.
   - `time_s -> t`
   - `h2_cm -> h`
   - `u -> u`
   - `batch -> batch_id`
3. 각 batch를 시간순으로 정렬한다.
4. 원래 데이터가 약 0.5초 간격이면, `infer_stride()`로 3초 간격에 해당하는 stride를 추정해 downsampling한다.
5. 다음 상태 예측용 target을 만든다.
   - `h_next`
   - `delta_h = h_next - h`
6. lag와 누적 유량 proxy feature를 만든다.
   - `u_lag_1..8`
   - `h_lag_1..3`
   - `dh_lag_1`, `dh_lag_2`
   - `u_mean_3`, `u_mean_5`, `u_mean_8`

여기서 lag feature를 넣은 이유는 두 번째 탱크 수위 `h2`만으로는 시스템 상태가 완전히 표현되지 않기 때문이다. 첫 번째 탱크 수위나 배관 내부 물의 양이 직접 관측되지 않으므로, 최근 pump 입력과 최근 수위 변화를 hidden state의 proxy로 사용한다.

### `dynamics_model.py`

수집 데이터로부터 pump dynamics model을 학습하고 저장/로드하는 파일이다.

현재 dynamics model은 LASSO regression이다. 예측 대상은 `h_next`가 아니라 `delta_h = h_next - h`이다.

```text
delta_h = f(h, sqrt_h, u, u_lag_1..8, u_mean_3/5/8, h_lag_1..3, dh_lag_1/2)
h_next = h + delta_h
```

`h_next`를 직접 예측하면 현재 수위 `h`가 매우 강한 feature가 되어 R2가 거의 1에 가깝게 나오기 쉽다. 그래서 실제로 중요한 것은 "3초 뒤에 수위가 얼마나 변하는가"인 `delta_h`이다. 이 방식이 제어 관점에서 더 의미가 있다.

LASSO를 쓴 이유는 다음과 같다.

- feature가 많아져도 불필요한 계수를 0에 가깝게 줄일 수 있다.
- 선형식 형태이므로 모델 구조와 feature별 영향을 해석하기 쉽다.
- 데이터 수가 아주 많지 않은 상황에서 과적합을 줄이는 데 유리하다.

모델 저장 파일 `pump_dynamics_model.npz`에는 다음이 들어간다.

- scaler 평균/표준편차
- LASSO coefficient/intercept
- 원래 단위로 환산한 coefficient
- residual standard deviation
- action list
- h range
- lag 개수
- coverage table

coverage table은 `(h bin, action)` 조합별 데이터 개수를 기록한다. DQN이 학습 중 데이터가 거의 없는 영역의 action을 선택하면 reward에서 penalty를 주는 데 사용된다.

### `train_dynamics_model.py`

dynamics model 학습용 CLI entry point이다.

실행:

```powershell
python .\train_dynamics_model.py
```

기본적으로 `.\data` 폴더의 모든 `.csv`, `.xlsx`, `.xls` 파일을 읽는다.

산출물:

- `pump_dynamics_model.npz`
- `dynamics_validation_report.csv`
- `pump_dynamics_model_holdout_batch_*.npz`

batch가 여러 개 있으면 leave-one-batch-out 방식으로 batch 하나를 validation set으로 빼고 나머지 batch로 model을 다시 학습한다. 이렇게 만든 holdout dynamics model들은 DQN 정책을 stress-test할 때 사용된다.

### `dynamics_validation.py`

dynamics model의 robust함을 평가하는 파일이다. 단순히 one-step R2만 보는 것이 아니라 다음 지표들을 함께 본다.

- one-step `delta_h` RMSE/MAE/R2
- one-step `h_next` RMSE/MAE/R2
- recursive rollout RMSE/MAE/final error
- action coverage summary
- low-coverage state-action warning

현재 validation report에서 one-step `h_next` R2는 대체로 약 `0.988..0.998`로 높다. 하지만 `delta_h` R2는 훨씬 낮고, recursive rollout에서는 batch에 따라 error가 누적되는 경우가 있다. 예를 들어 held-out batch 2의 rollout RMSE는 약 `1.90 cm`로 크게 나왔다.

이 결과의 해석은 다음과 같다.

- one-step 예측만 보면 모델이 매우 좋아 보일 수 있다.
- 하지만 제어기는 수백 step 동안 recursive하게 model을 사용하므로 rollout 검증이 더 중요하다.
- 일부 batch에서 rollout drift가 크다는 것은 아직 데이터 coverage 또는 hidden-state 표현이 부족할 수 있다는 신호다.

따라서 dynamics model은 one-step 예측 기준에서는 유효한 출발점이지만, 실제 하드웨어 성능까지 완전히 보증하지는 않는다. 이 불확실성을 줄이기 위해 holdout dynamics 평가와 global controller 평가를 추가했다.

### `pump_env.py`

DQN이 학습하는 reinforcement learning environment이다. 실제 Gym package를 쓰지는 않지만, 내부 구조는 일반적인 RL environment와 같다.

```text
state -> DQN -> action u -> learned dynamics model -> next h -> reward
```

#### State 설계

현재 state dimension은 12이다.

```text
state = [
  h2 / tank_height,
  target / tank_height,
  error / tank_height,
  clipped_integral_error / integral_limit,
  u_lag_1,
  u_lag_2,
  u_lag_3,
  h_lag_1,
  h_lag_2,
  h_lag_3,
  u_mean_30s,
  u_mean_60s
]
```

모든 수위는 tank height 기준으로 normalize하고, pump speed는 action range 기준으로 normalize한다.

이 state 설계에서 중요한 점은 `u_lag`와 `u_mean_30s/60s`이다. 실제 시스템에서는 tank1 수위나 배관 안에 남아 있는 물의 양이 직접 보이지 않는다. 그런데 이 hidden state는 h2의 미래 변화에 영향을 준다. 그래서 최근 pump action과 평균 pump action을 넣어 hidden tank1 상태를 간접적으로 표현했다.

#### Action 설계

현재 action space는 discrete pump speed이다.

```text
u in [8, 9, 10, 11, 12, 13, 14]
```

DQN은 각 state에서 이 7개 action의 Q-value를 출력하고, 가장 큰 Q-value를 가진 action을 선택한다.

action `13`, `14`는 더 빠른 상승을 위해 포함했지만, 실제 데이터에서 상대적으로 coverage가 적을 수 있다. 데이터가 부족한 action에 대해서는 dynamics model이 extrapolation을 수행하므로, 해당 action의 신뢰도를 높이기 위해서는 추가 trial 데이터가 필요하다.

#### Reward 설계

현재 main `RL_code`의 reward는 단순한 `-error^2`만이 아니라 pass/fail 목적에 맞춘 shaping reward이다.

구성은 다음과 같다.

- 기본 tracking penalty: `-(error / tank_height)^2`
- target band 안에 들어오면 bonus
- target band 밖이면 band로부터 떨어진 거리만큼 penalty
- target과 매우 가까우면 tight-error bonus
- pump action이 급격히 바뀌면 switching penalty
- 데이터 coverage가 부족한 `(h, u)` 조합을 선택하면 coverage penalty

따라서 episode reward가 양수로 나올 수 있다. 이는 Q-learning 정의에 어긋나는 것이 아니라, reward scale과 shaping 정의에 따른 결과다. 본 코드의 reward 해석은 다음과 같다.

> 기본 cost는 tracking error를 줄이는 음수 항으로 두었고, 평가 기준인 target band 진입/유지를 빨리 배우도록 작은 shaping bonus를 추가했다. 그래서 누적 reward가 양수가 될 수 있지만, policy의 목적은 여전히 수위 오차와 band violation을 줄이는 것이다.

비교 실험이 필요한 경우에는 `RL_code_wo_bonus_penalty` 폴더와 같이 negative-only reward 버전을 별도로 둘 수 있다. 현재 main code는 pass/fail 기준을 더 직접적으로 반영하는 reward shaping 버전이다.

### `dqn_agent.py`

DQN agent를 구현한 파일이다.

구성:

- `ReplayBuffer`
  - transition `(state, action, reward, next_state, done)` 저장
  - buffer size `50000`
- `QNetwork`
  - input: state dimension 12
  - hidden layer: 128 units, ReLU
  - hidden layer: 128 units, ReLU
  - output: action 개수 7
- `DQNAgent`
  - epsilon-greedy exploration
  - online Q-network
  - target Q-network
  - AdamW optimizer
  - Smooth L1 loss
  - gradient clipping

학습 update는 일반적인 DQN 방식이다.

```text
Q_target = reward + gamma * max_a Q_target(next_state, a)
loss = SmoothL1Loss(Q_online(state, action), Q_target)
```

target network는 일정 step마다 online network의 weight를 복사한다. 이 구조는 Q-learning 학습을 안정화하기 위한 장치다.

### `controller_training.py`

DQN 학습 episode를 생성하고 training loop를 수행하는 파일이다.

episode는 한 종류만 쓰지 않고 세 종류를 섞는다.

```text
50% final scenario:
  init h = 4.0
  target 5.2 for 200 steps
  target 4.5 for 200 steps

30% random setpoint:
  init h random
  target random in 4.0..5.8

20% recovery:
  low/high water level에서 시작
  target은 5.2 또는 4.5
```

이 설계의 이유는 다음과 같다.

- final scenario만 학습하면 특정 path에 과적합될 수 있다.
- random target을 섞으면 random target 평가 조건에 대응할 수 있다.
- recovery episode를 섞으면 목표 band 밖으로 벗어난 상태에서 다시 돌아오는 action을 배울 수 있다.

즉, 학습 목표는 "final path만 외우는 controller"가 아니라 "여러 초기 상태와 목표 수위에서도 band 안으로 들어가 유지하는 controller"이다.

### `train_dqn_controller.py`

DQN 학습용 CLI entry point이다.

실행:

```powershell
python .\train_dqn_controller.py --episodes 800 --plot
```

흐름:

1. `pump_dynamics_model.npz` 로드
2. `PumpLevelControlEnv` 생성
3. DQN 학습
4. `dqn_controller.pth` 저장
5. greedy policy로 final scenario 평가
6. `dqn_scenario_trace.csv` 저장
7. `pump_dynamics_model_holdout_batch_*.npz`가 있으면 각 holdout dynamics model에서도 같은 policy 평가

holdout dynamics model 평가를 넣은 이유는, 하나의 dynamics model에서만 pass한 policy가 실제 시스템에서 robust하다고 보기 어렵기 때문이다. batch 하나를 빼고 학습한 model들에서도 policy가 비슷하게 작동해야 실제 hardware mismatch에 대한 위험이 줄어든다.

### `controller_evaluation.py`

학습된 controller를 scenario에서 돌리고 성능 지표를 계산하는 helper 파일이다.

주요 기능:

- `run_scenario()`
  - phase별 target을 넣어 greedy rollout 생성
  - `time_s`, `setpoint`, `h`, `u`, `reward`, `abs_error` 기록
- `summarize_trace()`
  - RMS error
  - mean error
  - max error
- `evaluate_pass_fail()`
  - target의 ±10% band 계산
  - band에 들어간 뒤 끝까지 유지되는지 확인
  - settling time이 600초 미만인지 확인
- plotting 함수

control accuracy 평가 기준은 여기서 직접 반영된다.

```text
low  = target * 0.9
high = target * 1.1
pass = enter_and_remain_in_band and settling_time < 600 s
```

### `evaluate_dqn_controller.py`

저장된 `dqn_controller.pth`를 불러와 simulation test를 수행하는 CLI이다.

공식 final scenario simulation:

```powershell
python .\evaluate_dqn_controller.py --init-h 4.0 --phase1-setpoint 5.2 --phase1-steps 200 --phase2-setpoint 4.5 --phase2-steps 200 --plot
```

`200 step * 3 s = 600 s = 10 min`이다.

두 개의 random target을 사용하는 평가에서는 target 값만 변경하면 된다.

```powershell
python .\evaluate_dqn_controller.py --init-h 4.0 --phase1-setpoint 4.8 --phase1-steps 200 --phase2-setpoint 5.6 --phase2-steps 200 --plot
```

simulation trace는 `dqn_test_trace.csv`에 저장된다.

### `evaluate_global_controller.py`

정책이 특정 path에만 맞춰진 것이 아니라 더 넓은 범위에서도 작동하는지 검증하기 위한 global evaluation 코드이다.

평가 방식:

- 여러 초기 수위 grid
- 여러 target pair grid
- full dynamics model
- leave-one-batch-out holdout dynamics model
- optional noisy rollout

출력 파일:

- `global_controller_report.csv`
- `global_controller_phase_report.csv`
- `global_controller_summary.csv`
- `global_pass_rate_heatmap.csv`
- `global_eval_plots/*.png`

현재 `global_controller_summary.csv` 기준 결과는 다음과 같다.

```text
n_cases: 1960
n_phase_cases: 3920
scenario_pass_rate: 1.0
phase_pass_rate: 1.0
rms_error_mean: 0.265 cm
rms_error_p95: 0.510 cm
rms_error_max: 0.627 cm
settling_time_p95: 90 s
settling_time_max: 147 s
low_coverage_fraction_mean: 0.144
```

이 결과는 모델 기반 simulation에서는 policy가 final scenario뿐 아니라 더 넓은 target/initial state 조합에서도 안정적으로 pass했다는 근거가 된다. 다만 이것은 어디까지나 learned dynamics model 기반 검증이므로, 실제 물탱크에서의 성능을 100% 보장하지는 않는다.

### `run_real_dqn_controller.py`

실제 카메라/펌프 하드웨어에서 DQN controller를 실행하는 파일이다.

실행 예시:

```powershell
python .\run_real_dqn_controller.py --hardware-dir "..\data_collecting" --init-h 4.0 --phase1-setpoint 5.2 --phase1-steps 220 --phase2-setpoint 4.5 --phase2-steps 220
```

`--hardware-dir`는 기존 데이터 수집 프로젝트의 카메라/YOLO/pump 제어 코드를 불러오기 위한 경로다. 이 폴더 안에 다음 기능이 있다.

- YOLO model path
- camera index
- `SecondTankLevelDetector`
- `PwmSpeedPumpController`

실제 runtime 흐름은 다음과 같다.

```text
camera frame
  -> YOLO detector로 h2_cm 측정
  -> DQN state 구성
  -> dqn_controller.pth에서 action 선택
  -> pump.set_speed(u)
  -> 3초마다 반복
  -> real_runs/real_dqn_trace_*.csv 저장
```

중요한 점은 실제 runtime에서는 learned dynamics model이 수위를 simulate하지 않는다는 점이다. dynamics model은 state dimension, action list, history length, tank height, control period 같은 metadata를 맞추는 데만 쓰이고, 실제 next h는 카메라 측정값에서 온다.

출력:

- `real_runs/real_dqn_trace_*.csv`
- `openpyxl`이 설치되어 있으면 `.xlsx` report도 저장
- 종료 시 recorded trace 기준 pass/fail table 출력

현재 실제 장비 테스트에서 관찰된 중요한 한계가 있다. DQN-only control을 실행했을 때 목표 5.2 cm 구간에서 초기에 5.8 cm를 넘는 overshoot가 발생했다. 이는 simulation에서는 pass했지만 실제 물탱크와 학습 dynamics model 사이에 mismatch가 있다는 뜻이다.

가능한 원인:

- 최소 action이 `u=8`이라 물을 완전히 멈추거나 더 약하게 줄 수 없다.
- tank1/배관 지연 때문에 pump를 줄여도 h2가 계속 상승한다.
- `u=13`, `u=14` 및 여러 h 영역의 데이터 coverage가 부족하다.
- dynamics model의 recursive rollout drift가 일부 batch에서 컸다.

현재 main runtime은 rule-based safety guard로 action을 덮어쓰지 않는다. 카메라 측정값을 기반으로 DQN이 선택한 action을 그대로 pump에 보낸다. 따라서 실제 하드웨어 성능을 개선하기 위해서는 추가 데이터 수집과 action space 재설계가 필요하다.

## 3. 강화학습 설계의 핵심 논리

### 왜 DQN인가?

물탱크 제어에서 action은 pump speed의 discrete 값이다.

```text
u = 8, 9, 10, 11, 12, 13, 14
```

연속 제어가 아니라 몇 개의 speed 중 하나를 고르는 문제이므로, DQN처럼 discrete action Q-value를 학습하는 방법이 자연스럽다.

DQN은 state를 입력받아 각 action의 expected return을 출력한다.

```text
Q(s, u=8), Q(s, u=9), ..., Q(s, u=14)
```

실행 시에는 가장 큰 Q-value를 가진 action을 선택한다.

### 왜 dynamics model을 먼저 학습했는가?

실제 물탱크에서 DQN을 처음부터 탐험시키면 위험하고 시간이 오래 걸린다. 수위가 너무 올라가거나 내려갈 수 있고, 수백 episode를 실제 장비에서 반복하기 어렵다.

그래서 먼저 수집 데이터로 model-based simulator를 만들었다.

```text
real data -> learned dynamics model -> simulated RL environment -> DQN training
```

이 구조의 장점:

- 실제 장비를 계속 돌리지 않고도 많은 episode 학습 가능
- 여러 target과 초기 상태를 빠르게 실험 가능
- holdout dynamics model을 만들어 policy robustness를 확인 가능

단점:

- dynamics model이 틀린 영역에서는 DQN도 잘못된 action을 배울 수 있다.
- 데이터 coverage가 부족한 action/state에서는 extrapolation 문제가 생긴다.

그래서 coverage penalty와 global evaluation을 추가했다.

### 데이터 선택이 DQN 안에서 active하게 되는가?

현재 코드는 DQN이 학습하면서 실제 데이터를 새로 선택해서 수집하는 active learning 구조는 아니다. 즉, DQN이 "이 영역의 데이터가 부족하니 실제 실험을 다시 수행하라"라고 자동으로 data collection을 하지는 않는다.

대신 다음 방식으로 data selection 문제를 반영한다.

1. `pump_data.py`가 여러 trial 파일을 자동으로 모은다.
2. `dynamics_model.py`가 `(h, u)` coverage table을 저장한다.
3. `pump_env.py`가 coverage가 낮은 action을 선택하면 reward penalty를 준다.
4. `evaluate_global_controller.py`가 low-coverage fraction과 worst-case scenario를 보여준다.

따라서 현재 구조는 "active data collection"이라기보다 "offline data 기반 model-based RL + coverage-aware policy learning"이라고 설명하는 것이 정확하다.

## 4. 현재 결과 해석

### Dynamics model

`dynamics_validation_report.csv` 기준으로 one-step `h_next` R2는 대부분 `0.99`에 가깝다. 그러나 이것만으로 robust하다고 판단하면 안 된다.

더 중요한 관찰은 다음이다.

- `delta_h` 예측은 훨씬 어려운 문제라 R2가 낮다.
- recursive rollout에서는 일부 held-out batch에서 error가 크게 누적된다.
- 특히 batch 2 rollout RMSE가 약 `1.90 cm`로 크다.

즉, dynamics model은 "local one-step prediction"에는 강하지만, long-horizon simulation에서는 아직 데이터와 hidden-state 표현의 한계가 남아 있다.

### DQN simulation evaluation

global evaluation 결과:

```text
1960 scenario pass rate: 100%
3920 phase pass rate: 100%
RMS error mean: 0.265 cm
RMS error p95: 0.510 cm
Max settling time: 147 s
```

평가 기준인 "settling time < 10 min"과 비교하면 simulation에서는 충분한 margin이 있다. `147 s`는 10분보다 훨씬 짧다.

이 결과의 해석은 다음과 같다.

> 학습된 policy가 official scenario 하나에만 맞춰진 것이 아니라, 초기 수위와 목표 수위 조합을 grid로 바꿔가며 1960개 모델 기반 scenario에서 검증되었다. 모든 scenario에서 ±10% band에 settling time 10분 이내로 진입 및 유지했다.

단, 이 결과는 learned dynamics model 위에서의 결과다. 실제 장비에서는 model mismatch가 있으므로, simulation pass와 hardware pass를 구분해서 설명해야 한다.

### Real hardware test에서의 현재 한계

실제 장비 테스트에서는 목표 5.2 cm로 올라가는 과정에서 5.8 cm를 넘는 overshoot가 관찰되었다. 이것은 DQN이 simulation에서는 적절히 제어했지만, 실제 시스템에서는 최소 pump speed와 tank1 delay 때문에 더 강하게 상승한 것이다.

이 문제를 해결하려면 rule-based override를 추가하는 것보다 RL 설계 자체를 보완하는 것이 더 낫다. rule-based guard는 pass에는 도움이 될 수 있지만, "학습된 강화학습 controller"라는 설명이 약해질 수 있다.

더 좋은 보완 방향:

- `u=0` 또는 더 낮은 pump speed action을 action space에 포함
- 5.0..5.8 cm 근처에서 `u=0, 4, 6, 8` 같은 낮은 action 데이터를 수집
- 4.0..5.8 cm 구간에서 `u=8..14` 데이터를 균형 있게 추가
- recovery data를 추가해 overshoot 이후 내려오는 동작 학습
- 새 데이터로 dynamics model과 DQN을 다시 학습
- global evaluation + real short dry-run으로 재검증

## 5. 평가 기준별 구현 설명

### Control Accuracy (20 pts)

설명 포인트:

- DQN policy는 target의 ±10% band를 기준으로 평가한다.
- settling time은 band에 들어간 뒤 끝까지 유지되는 최초 시점으로 계산한다.
- simulation에서는 1960개 scenario에서 pass rate 100%가 나왔다.
- final scenario뿐 아니라 random target pair와 다양한 초기 수위에서 평가했다.

관련 파일:

- `controller_evaluation.py`
- `evaluate_dqn_controller.py`
- `evaluate_global_controller.py`

### Data (20 pts)

설명 포인트:

- 여러 trial 파일을 `data` 폴더에 넣으면 자동으로 읽는다.
- `valid == 1` filtering을 수행한다.
- 0.5초 raw log를 3초 control period에 맞게 downsample한다.
- `u_lag`, `h_lag`, `u_mean` feature를 만들어 hidden tank state를 보완한다.
- batch 단위 leave-one-batch-out validation으로 trial 간 일반화를 확인한다.
- coverage table로 부족한 `(h, u)` 조합을 확인한다.

관련 파일:

- `pump_data.py`
- `dynamics_validation.py`
- `train_dynamics_model.py`

### Control Code Explanation (40 pts)

설명 포인트:

- 전체 pipeline이 data -> dynamics model -> RL environment -> DQN -> evaluation -> real runtime으로 분리되어 있다.
- dynamics model은 LASSO로 `delta_h`를 예측한다.
- DQN state에는 target/error뿐 아니라 hidden tank proxy가 들어간다.
- action은 discrete pump speed `8..14`이다.
- reward는 tracking error, band 유지, action switching, data coverage를 함께 고려한다.
- training episode는 final/random/recovery를 섞어 overfitting을 줄인다.
- saved checkpoint `dqn_controller.pth`는 real runtime에서 그대로 사용된다.

관련 파일:

- `settings.py`
- `dynamics_model.py`
- `pump_env.py`
- `dqn_agent.py`
- `controller_training.py`
- `train_dqn_controller.py`
- `run_real_dqn_controller.py`

### 제출 자료 구성 (20 pts)

제출 자료 구성 예시:

1. 문제 정의: 두 target level을 10분 내 settling, ±10% 유지
2. 데이터 수집: 여러 trial, valid filtering, 3초 downsample
3. dynamics model: LASSO `delta_h` model, lag feature, validation
4. RL 설계: state/action/reward/DQN 구조
5. 학습 전략: final/random/recovery episode mixture
6. 평가: final scenario, holdout dynamics, global grid
7. 실제 장비 연결: camera measurement -> DQN action -> pump command
8. 한계와 보완: hardware overshoot, low/off action data 필요

## 6. 실행 명령어 정리

작업 폴더로 이동:

```powershell
cd .\RL_code
```

dynamics model 학습:

```powershell
python .\train_dynamics_model.py
```

DQN 학습:

```powershell
python .\train_dqn_controller.py --episodes 800 --plot
```

공식 scenario simulation:

```powershell
python .\evaluate_dqn_controller.py --init-h 4.0 --phase1-setpoint 5.2 --phase1-steps 200 --phase2-setpoint 4.5 --phase2-steps 200 --plot
```

random target simulation 예시:

```powershell
python .\evaluate_dqn_controller.py --init-h 4.0 --phase1-setpoint 4.8 --phase1-steps 200 --phase2-setpoint 5.6 --phase2-steps 200 --plot
```

global evaluation:

```powershell
python .\evaluate_global_controller.py
```

실제 하드웨어 테스트:

```powershell
python .\run_real_dqn_controller.py --hardware-dir "..\data_collecting" --init-h 4.0 --phase1-setpoint 5.2 --phase1-steps 220 --phase2-setpoint 4.5 --phase2-steps 220
```

`200 step`은 정확히 10분이고, `220 step`은 11분이다. 평가 시간이 정확히 10분으로 지정된 경우에는 `200`을 사용한다. settling 이후 유지 여부까지 더 길게 기록하는 실험에서는 `220`을 사용할 수 있다.
