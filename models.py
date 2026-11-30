"""실험에 쓰는 모델 정의.

수업 순서와 맞춰 네 가지 모델을 준비했다.

    cnn_basic     9장  : 직접 설계한 간단한 CNN (기준 모델)
    cnn_tuned     10장 : 층을 늘리고 BatchNorm, Dropout을 추가한 CNN
    resnet18      11장 : ImageNet 사전학습 ResNet18
    mobilenet_v3  11장 : ImageNet 사전학습 MobileNetV3-Large (가볍고 빠름)

사전학습 모델은 두 가지 방식으로 쓸 수 있다 (12장 내용).
    finetune : 모든 층을 다시 학습 (파인튜닝)
    transfer : 마지막 분류층만 학습하고 나머지는 고정 (전이학습)
"""
import torch.nn as nn
from torchvision import models

MODEL_NAMES = ["cnn_basic", "cnn_tuned", "resnet18", "mobilenet_v3"]
PRETRAINED_MODELS = {"resnet18", "mobilenet_v3"}


class CNNBasic(nn.Module):
    """9장 스타일의 기준 CNN: (합성곱 2번 + 풀링) 블록 2개 + 전결합층."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                          # 224 → 112
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                          # 112 → 56
        )
        # 입력 크기가 바뀌어도 동작하도록 4×4로 평균 풀링한 뒤 펼친다
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128), nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def _conv_bn_block(c_in: int, c_out: int, drop: float) -> nn.Sequential:
    """10장 튜닝 기법을 적용한 블록: Conv-BN-ReLU 두 번 + MaxPool + Dropout."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Dropout(drop),
    )


class CNNTuned(nn.Module):
    """10장 스타일의 개선 CNN: 블록을 3개로 늘리고 BatchNorm과 Dropout을 추가."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            _conv_bn_block(3, 32, 0.2),     # 224 → 112
            _conv_bn_block(32, 64, 0.3),    # 112 → 56
            _conv_bn_block(64, 128, 0.4),   # 56 → 28
        )
        self.pool = nn.AdaptiveAvgPool2d(1)  # 채널마다 평균 → 128차원 벡터
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(name: str, mode: str = "finetune", pretrained: bool = True,
                num_classes: int = 2) -> nn.Module:
    """이름으로 모델을 만든다.

    Args:
        name: MODEL_NAMES 중 하나
        mode: 사전학습 모델일 때 "finetune"(전체 학습) 또는 "transfer"(마지막 층만 학습)
        pretrained: True면 ImageNet 가중치를 내려받는다.
                    웹앱처럼 학습된 가중치를 바로 덮어쓸 때는 False로 해서 다운로드를 생략한다.
        num_classes: 출력 클래스 수 (이진 분류이므로 2)
    """
    if name == "cnn_basic":
        return CNNBasic(num_classes)
    if name == "cnn_tuned":
        return CNNTuned(num_classes)

    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        net = models.resnet18(weights=weights)
        if mode == "transfer":
            _freeze(net)
        # 마지막 전결합층을 2클래스 출력으로 교체 (새로 만든 층은 학습 대상)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        return net

    if name == "mobilenet_v3":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        net = models.mobilenet_v3_large(weights=weights)
        if mode == "transfer":
            _freeze(net)
        last = net.classifier[-1]
        net.classifier[-1] = nn.Linear(last.in_features, num_classes)
        return net

    raise ValueError(f"알 수 없는 모델 이름: {name} (가능: {MODEL_NAMES})")


def _freeze(net: nn.Module) -> None:
    """모든 파라미터의 경사 계산을 끈다 (전이학습). 이후 교체하는 마지막 층만 학습된다."""
    for p in net.parameters():
        p.requires_grad = False


def count_params(net: nn.Module) -> tuple[int, int]:
    """(학습되는 파라미터 수, 전체 파라미터 수)"""
    total = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return trainable, total
