"""
치이카와 굿즈 인식 모델 공통 모듈
- 백본: DINOv2 ViT-S/14 (timm)
- 헤드: 코사인 분류기 (CosFace 마진). 분류와 동시에 '상품 임베딩'을 만들어서
        나중에 번개장터 매물 사진이 같은 상품인지 비교(유사도)할 때도 그대로 쓴다.
- 증강: 공식몰 흰 배경 사진 -> 실제 폰 사진처럼 보이게 (배경 합성, 크기·각도·색·블러)
"""
import io, random, math
import numpy as np
from PIL import Image, ImageOps, ImageFilter, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms as T

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
BACKBONE = 'vit_small_patch14_dinov2.lvd142m'
IMG = 224


# ---------------------------------------------------------------- 모델
class GoodsNet(nn.Module):
    def __init__(self, num_classes, pretrained=True, backbone=BACKBONE, scale=30.0, margin=0.2):
        super().__init__()
        import timm
        try:
            self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, img_size=IMG)
        except TypeError:   # ViT 가 아닌 백본(resnet 등)
            self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        d = self.backbone.num_features
        self.weight = nn.Parameter(torch.randn(num_classes, d) * 0.01)
        self.s, self.m = scale, margin

    def embed(self, x):
        return F.normalize(self.backbone(x), dim=-1)

    def forward(self, x, labels=None):
        e = self.embed(x)
        cos = e @ F.normalize(self.weight, dim=-1).T          # [B, C] 코사인 유사도
        if labels is not None and self.m > 0:                  # 학습 때만 정답 클래스에 마진
            cos = cos - self.m * F.one_hot(labels, cos.shape[1])
        return self.s * cos, e

    def freeze_except_last(self, n_blocks):
        if not hasattr(self.backbone, 'blocks'):   # ViT 가 아니면 전체 학습
            return
        for p in self.backbone.parameters():
            p.requires_grad = False
        blocks = self.backbone.blocks
        for b in blocks[len(blocks) - n_blocks:]:
            for p in b.parameters():
                p.requires_grad = True
        for p in self.backbone.norm.parameters():
            p.requires_grad = True


# ---------------------------------------------------------------- 이미지 처리
def open_rgb(path_or_bytes):
    im = Image.open(io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes)
    im = ImageOps.exif_transpose(im)
    if im.mode in ('RGBA', 'LA', 'P'):
        im = im.convert('RGBA')
        bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return im.convert('RGB')


def letterbox(im, size=IMG, fill=(255, 255, 255)):
    """비율을 유지한 채 정사각형으로 (사진 속 인형이 잘리지 않게)"""
    w, h = im.size
    s = size / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    out = Image.new('RGB', (size, size), fill)
    out.paste(im, ((size - im.size[0]) // 2, (size - im.size[1]) // 2))
    return out


normalize = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])


def eval_tensor(im):
    return normalize(letterbox(im))


# ---------------------------------------------------------------- 학습용 증강
def _fg_mask(im, thr=238):
    """흰 배경 제품 사진에서 배경(테두리와 이어진 밝은 영역)을 찾아 전경 마스크 생성"""
    from scipy import ndimage
    a = np.asarray(im.convert('RGB'), dtype=np.uint8)
    bright = (a.min(axis=2) >= thr)
    lab, n = ndimage.label(bright)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    bg = np.isin(lab, list(border))
    fg = ~bg
    fg = ndimage.binary_opening(fg, iterations=1)
    if fg.mean() < 0.02:          # 배경 검출 실패 시 전체를 전경으로
        fg[:] = True
    m = Image.fromarray((fg * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
    return m


def _random_background(size, pool=None):
    w, h = size
    r = random.random()
    if pool and r < 0.35:
        # 다른 학습 이미지를 크게 흐려서 배경으로 (책상·방 느낌)
        bg = random.choice(pool).resize((w, h)).filter(ImageFilter.GaussianBlur(random.uniform(6, 16)))
        return bg
    if r < 0.6:
        c = tuple(random.randint(60, 250) for _ in range(3))
        bg = Image.new('RGB', (w, h), c)
    elif r < 0.85:
        c1 = np.array([random.randint(40, 255) for _ in range(3)])
        c2 = np.array([random.randint(40, 255) for _ in range(3)])
        t = np.linspace(0, 1, h)[:, None, None]
        bg = Image.fromarray((c1 * (1 - t) + c2 * t).repeat(w, axis=1).astype(np.uint8))
    else:
        base = np.random.randint(80, 230, (h // 8 + 1, w // 8 + 1, 3)).astype(np.uint8)
        bg = Image.fromarray(base).resize((w, h), Image.BICUBIC).filter(ImageFilter.GaussianBlur(3))
    return bg


def _bag_glare(im):
    """비닐 포장 반사광 흉내: 반투명 흰 사선 몇 개"""
    w, h = im.size
    ov = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for _ in range(random.randint(1, 3)):
        x = random.randint(0, w)
        d.polygon([(x, 0), (x + w * 0.08, 0), (x - w * 0.3, h), (x - w * 0.38, h)], fill=(255, 255, 255, random.randint(30, 80)))
    ov = ov.filter(ImageFilter.GaussianBlur(4))
    return Image.alpha_composite(im.convert('RGBA'), ov).convert('RGB')


class TrainAug:
    """공식 사진 1장 -> 실사진 같은 학습 이미지 1장"""

    def __init__(self, bg_pool=None, p_bg=0.85):
        self.bg_pool = bg_pool
        self.p_bg = p_bg
        self.geo = T.Compose([
            T.RandomResizedCrop(IMG, scale=(0.45, 1.0), ratio=(0.8, 1.25)),
            T.RandomHorizontalFlip(),
            T.RandomApply([T.RandomRotation(20, fill=0)], p=0.5),
            T.RandomPerspective(0.25, p=0.3),
        ])
        self.color = T.Compose([
            T.ColorJitter(0.4, 0.4, 0.3, 0.04),
            T.RandomGrayscale(0.03),
            T.RandomApply([T.GaussianBlur(5, (0.1, 2.0))], p=0.3),
        ])

    def __call__(self, im):
        if random.random() < self.p_bg:
            # 배경 합성: 인형을 줄여서 다른 배경 위 임의 위치에 놓는다
            m = _fg_mask(im)
            s = random.uniform(0.55, 1.0)
            W = H = max(im.size)
            bg = _random_background((W, H), self.bg_pool)
            fw, fh = int(im.size[0] * s), int(im.size[1] * s)
            fim, fm = im.resize((fw, fh)), m.resize((fw, fh))
            x, y = random.randint(0, W - fw), random.randint(0, H - fh)
            bg.paste(fim, (x, y), fm)
            im = bg
        else:
            im = letterbox(im, max(im.size))
        if random.random() < 0.25:
            im = _bag_glare(im)
        im = self.color(self.geo(im))
        if random.random() < 0.3:   # 저화질 폰 사진/압축 흉내
            q = random.randint(25, 70)
            buf = io.BytesIO(); im.save(buf, 'JPEG', quality=q); im = Image.open(buf).convert('RGB')
        return normalize(im)
