# Part 2: Controlled Generation

본 보고서는 텍스트 프롬프트 외에 추가적인 구조적 제어(Structural Conditioning)를 가할 때 발생하는 Fidelity-Creativity Trade-off를 분석한다. 이를 위해 다양한 사물 및 풍경을 포함한 20개의 데이터셋을 구축하고, Stable Diffusion 1.5 기반의 Canny ControlNet을 활용하여 제어 강도(Conditioning Scale)에 따른 변화를 실험하였다.

## 1. Fidelity-Creativity Tradeoff 분석
ControlNet 제어 강도(Scale)를 $0.2$에서 $1.3$으로 증가시키며 생성된 이미지들의 정량 평가 결과, 뚜렷한 상충 관계(Trade-off)가 관찰되었다.

- **Structural Fidelity (형태 보존력)**: Scale이 증가함에 따라 Edge IoU 수치는 0.08(Scale 0.2)에서 0.20(Scale 1.3)으로 꾸준히 상승하였다. 이는 모델이 원본 이미지의 기하학적 형태를 성공적으로 보존함을 의미한다.
- **Semantic Creativity (의미론적 창의성)**: 반면, 텍스트 프롬프트와의 일치도를 나타내는 CLIP 점수는 Scale 0.8 부근에서 정점(29.83)을 기록한 뒤 하락세로 전환되었다. 
- **분석 (Conditioning과 노이즈 스케줄)**: ControlNet은 매 timestep마다 U-Net 구조에 Zero-convolution을 통한 잔차(residual) 특성을 주입한다. 특히, 확산 과정(Diffusion process)의 초반 timestep(고노이즈 상태)에서 입력되는 구조적 제어 신호가 이미지의 전반적인 형태를 결정짓는 데 핵심적인 역할을 한다. Scale이 지나치게 강해지면(>1.0), 노이즈 스케줄의 전 단계에 걸쳐 구조적 제약이 프롬프트 임베딩의 영향력을 압도하게 되어 생성의 다양성과 자연스러움이 제한된다. 본 실험에서는 **Scale 0.8 ~ 1.0 구간**이 구조를 유지하면서도 텍스트 기반의 사실성을 부여하는 가장 이상적인 Sweet Spot으로 확인되었다.

## 2. Failure Cases Analysis (실패 사례 분석)
실험 결과 중 특징적인 3가지 실패 사례를 선정하고 원인을 분석하였다.

### 2.1 Weak Edge Extraction (ID 010: Desktop Computer)
- **증상**: 전체 평균 CLIP 점수가 29-30인 반면, 23~24 수준의 최하위 점수를 기록하였으며 형태 보존율(IoU)도 0.07에 불과하였다.
- **원인 (알고리즘 한계)**: 키보드의 자판이나 모니터 반사광 등 자잘하고 불규칙한 고주파(High-frequency) 노이즈가 Canny 엣지로 너무 많이 추출되었다. 모델이 이 복잡한 노이즈 선형을 유의미한 구조로 해석하지 못해 형태 보존과 의미 생성이 동시에 붕괴되는 결과를 낳았다.

### 2.2 Conditioning Conflict (ID 015: Stop Sign)
- **증상**: 약한 제어(Scale 0.2)에서는 CLIP 점수 34.17을 기록하며 완벽한 정지 표지판을 생성했으나, 강도가 0.5 이상으로 올라가자 CLIP 점수가 28.12로 급락하였다.
- **원인 (구조-텍스트 충돌)**: 원본 표지판의 "STOP" 텍스트 윤곽선이 이중선 형태의 엣지 맵으로 강제 주입되었다. Diffusion 모델은 본래 타이포그래피 생성에 취약한데, ControlNet이 기하학적으로 복잡한 텍스트 엣지를 강제로 채우도록 유도(Conditioning)하면서 렌더링에 심각한 아티팩트가 발생하였다.

### 2.3 Over-conditioning (ID 001: Sports Car)
- **증상**: Scale이 1.3일 때 Edge IoU는 0.34로 가장 완벽한 구조적 모방을 보였으나, CLIP 점수는 28.66(Scale 0.5)에서 27.21(Scale 1.0)로 오히려 하락하였다.
- **원인 (노이즈 과적합)**: 스포츠카 차체의 빛 반사(Reflection)나 배경 도로의 미세한 질감까지 엣지로 강제되었다. 결과적으로 모델이 자동차 본연의 렌더링보다는 원본의 잡음을 묘사하는 데 집착하게 되어, 사진으로서의 사실성(Realism)을 상실하는 과적합(Over-conditioning)이 발생하였다.
