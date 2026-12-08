"""데이터셋과 전처리(transform) 정의.

학습(train.py)과 추론(predict.py)이 같은 전처리를 쓰도록 한곳에 모았다.
"""
import random
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from config import CLASSES, IMAGENET_MEAN, IMAGENET_STD


class RandomRot90:
    """0/90/180/270도 중 하나로 무작위 회전.

    결정은 어느 방향에서 봐도 같은 결정이므로 회전시켜도 정답이 바뀌지 않는다.
    임의 각도 회전과 달리 모서리에 검은 빈 공간이 생기지 않는다.
    """

    def __call__(self, img: Image.Image) -> Image.Image:
        return img.rotate(90 * random.randint(0, 3), expand=True)


def build_transforms(img_size: int = 224, resize: int = 256, aug: bool = True):
    """(학습용 transform, 평가용 transform) 을 만든다.

    평가용: 짧은 변을 resize로 줄이고 가운데를 img_size로 자른다 (수업 12장과 같은 방식).
    학습용: 같은 크기로 줄인 뒤 "무작위 위치"를 자르고, 뒤집기·회전·밝기 변화를 준다.
            확대 배율(resize)은 평가 때와 같게 유지해서 결정의 크기가 달라지지 않게 했다.
    """
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    eval_tf = transforms.Compose([
        transforms.Resize(resize),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        normalize,
    ])
    if not aug:
        return eval_tf, eval_tf

    train_tf = transforms.Compose([
        transforms.Resize(resize),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        RandomRot90(),
        # 흰 종이 소금 영상(8K)만 유난히 흐려서 "흐리면 소금"이라는 지름길이 생겼다.
        # 두 클래스 모두 무작위로 흐리게 만들어 선명도가 정답의 단서가 되지 않게 한다.
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=9, sigma=(0.5, 2.5))], p=0.5),
        # 조명 조건이 바뀌어도 맞히도록 밝기·대비를 흔든다.
        # 색조(hue)는 건드리지 않는다: 하얀 결정의 색은 바뀌면 안 되는 정보이기 때문
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1),
        transforms.ToTensor(),
        normalize,
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.15)),
    ])
    return train_tf, eval_tf


class FrameDataset(Dataset):
    """dataset/<split>/<클래스>/*.jpg 구조를 읽는 데이터셋.

    torchvision의 ImageFolder와 같은 폴더 구조를 쓰지만, 라벨 번호를 config.CLASSES
    순서로 고정한다. test_unseen 처럼 한 클래스 폴더만 있는 경우에도 라벨이
    어긋나지 않게 하기 위해 직접 만들었다.
    """

    def __init__(self, root: Path, transform=None):
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []
        for label, cls in enumerate(CLASSES):
            for path in sorted((Path(root) / cls).glob("*.jpg")):
                self.samples.append((path, label))
        self.targets = [label for _, label in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

    def session_ids(self) -> list[str]:
        """각 샘플이 속한 세션 이름 ("salt1_s03" 등). split_dataset.py가 붙인 접두어를 쓴다."""
        return ["_".join(p.name.split("_")[:2]) for p, _ in self.samples]
