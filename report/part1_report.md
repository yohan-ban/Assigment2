# Part 1: Text-to-Image Generation and Hyperparameter Exploration

본 보고서는 Stable Diffusion 1.5 모델을 기반으로 텍스트 프롬프트 기반 이미지 생성(Text-to-Image Generation) 시 주요 하이퍼파라미터(Scheduler, Number of Inference Steps, Classifier-Free Guidance Scale)가 생성 품질에 미치는 영향을 분석한다. 

실험은 5가지 카테고리의 다양한 프롬프트를 대상으로 진행되었다.
- **다중 객체 (Multi-object)**: a cat and a dog sitting on a wooden bench in a park
- **클로즈업 (Close-up)**: a close-up portrait of a Viking warrior with rough skin and a magnificent beard
- **추상적 개념 (Abstract)**: the warmth of spring expressed in multiple colors
- **풍경 (Landscape)**: a peaceful beach with palm trees
- **커스텀 (Custom)**: a futuristic cyberpunk city with neon lights and flying cars

정량적 평가는 생성된 이미지와 텍스트 프롬프트 간의 의미론적 유사도를 측정하는 CLIP Score를 활용하였다.

## 1.1 Scheduler Sweep (스케줄러 비교)
서로 다른 노이즈 제거 스케줄러(`ddpm`, `ddim`, `euler`, `dpm_multi`)를 동일한 조건(50 Steps, CFG 7.5)에서 비교하였다.

- **결과**: `ddim`(32.08), `dpm_multi`(32.05), `euler`(31.94)는 유사하게 높은 CLIP 점수를 기록하며 우수한 텍스트 반영도를 보였다. 반면 구형 스케줄러인 `ddpm`은 31.56으로 상대적으로 낮은 점수를 기록하였다.
- **분석 및 이론적 배경**: 
  - **DDIM의 결정론성**: DDIM은 확률적(Stochastic) 요소를 배제한 Non-Markovian forward process($\eta=0$)를 채택하여, 동일한 초기 노이즈와 프롬프트에 대해 항상 동일한 이미지를 생성하는 결정론적(Deterministic) 특성을 지닌다.
  - **DPM-Solver의 효율성**: 최신 스케줄러인 `dpm_multi`(DPM-Solver)는 PF-ODE(Probability Flow ODE)의 고차 근사(High-order approximation)와 Semi-linear 구조를 활용한다. 이는 적은 스텝 수에서도 노이즈 예측 및 수렴 속도가 뛰어나며, DDPM에 비해 훨씬 효율적이고 선명한 이미지를 생성하는 데 유리함을 확인하였다. 이후 실험에서는 성능이 안정적인 `dpm_multi` 스케줄러를 채택하여 실험을 진행하였다.

## 1.2 Steps Sweep (추론 스텝 수 변화)
`dpm_multi` 스케줄러와 CFG 7.5로 고정한 상태에서 Inference Steps를 5에서 100까지 변화시키며 품질을 측정하였다.

- **결과**: 
  - 5 Steps (30.43): 노이즈가 덜 제거되어 흐릿하거나 형체를 알아보기 힘든 결과가 나타났다.
  - 10 ~ 20 Steps (31.60 ~ 31.90): 점수가 가파르게 상승하며 이미지의 디테일이 갖춰지기 시작했다.
  - 30 Steps (32.09): 정점에 도달하며 프롬프트를 완벽하게 반영한 이미지가 생성되었다.
  - 50 ~ 100 Steps (32.05 ~ 32.07): 점수가 포화(Saturate)되어 더 이상 유의미한 성능 향상이 관찰되지 않았다.
- **분석 (ODE 이산화 오차와의 관계)**: Diffusion 모델의 샘플링 과정은 연속적인 PF-ODE(Probability Flow ODE)를 유한한 스텝으로 나누어 푸는(Discretization) 과정과 같다. 스텝 수가 너무 적을 경우(예: 5 스텝) 궤적을 근사하는 과정에서 **ODE 이산화 오차(Discretization Error)**가 크게 누적되어 최종 이미지의 품질이 훼손된다. 반면, 스텝 수가 일정 수준(30 스텝) 이상으로 증가하면 이산화 오차가 시각적으로 인지 불가능한 수준까지 감소(Converge)하므로, 스텝 수를 더 늘려도(예: 100 스텝) 품질 향상은 미미하게 되는 Diminishing Return 현상이 발생한다. 따라서 30 스텝 부근이 생성 품질과 연산 효율성 간의 최적의 타협점(Sweet Spot)이다.

## 1.3 CFG Scale Sweep (Classifier-Free Guidance 강도 변화)
스텝 수를 30으로 고정하고 CFG Scale을 1.0에서 20.0까지 변화시키며 프롬프트 제어력을 테스트하였다.

- **결과**:
  - CFG 1.0 (28.40): 조건부 생성이 거의 무시되어 텍스트와 무관한 랜덤한 이미지가 생성되었다.
  - CFG 7.5 (32.09): 안정적인 품질과 높은 의미 일치도를 보였다.
  - CFG 10.0 (32.25): CLIP 점수가 최고조에 달하며 프롬프트의 디테일이 가장 강하게 반영되었다.
  - CFG 15.0 ~ 20.0 (31.84): 점수가 다시 하락하였다.
- **분석 및 이론적 배경**: CFG는 $\tilde{\epsilon} = \epsilon_{uncond} + w \cdot (\epsilon_{cond} - \epsilon_{uncond})$ 수식을 통해 조건부(Conditional) 방향으로의 스코어(Score)를 증폭시킨다. 가중치 $w$(Scale)가 증가함에 따라 Score 함수가 강하게 외삽(Extrapolation)되어 프롬프트 반영도가 높아진다. 하지만 $w$가 10.0을 초과하여 지나치게 높아지면, 프롬프트를 강제로 반영하려는 과정에서 색상 포화(Color Saturation), 대비 왜곡, 아티팩트 발생 등 이미지의 시각적 자연스러움이 파괴되는 현상(Over-saturation/Over-contrast)이 발생하여 도리어 CLIP 점수가 하락함을 알 수 있다. 따라서 프롬프트 반영과 이미지 자연스러움의 균형을 위해 **CFG 7.5 ~ 10.0** 구간을 사용하는 것이 가장 적합하다.
