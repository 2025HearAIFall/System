# train_10mb_xl.py
# 목표: INT8 기준 ≈ 10MB (9~11MB 범위) CNN+BiGRU+Attention 모델
import os, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader

# ===============================
# 0) Utils
# ===============================
def seed_all(seed: int = 42):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def estimate_model_sizes(num_params):
    # rough estimates in MB
    fp32 = num_params * 4 / (1024**2)
    fp16 = num_params * 2 / (1024**2)
    int8 = num_params * 1 / (1024**2)
    return fp32, fp16, int8

# ===============================
# 1) Dataset
# ===============================
class MFCCDataset(Dataset):
    def __init__(self, mfcc_dir, label_csv, max_len=128, augment=False):
        self.data = []
        self.labels = []
        self.label_map = {}
        self.mfcc_dir = Path(mfcc_dir)
        self.max_len = max_len
        self.augment = augment

        df = pd.read_csv(label_csv)
        classes = sorted(df['emotion'].unique())
        self.label_map = {label: idx for idx, label in enumerate(classes)}
        self.inv_label_map = {v: k for k, v in self.label_map.items()}

        for _, row in df.iterrows():
            path = self.mfcc_dir / f"{row['file']}.npy"
            if path.exists():
                self.data.append(path)
                self.labels.append(self.label_map[row['emotion']])

    def __len__(self): return len(self.data)

    def spec_augment(self, x):
        # x: [40, T]
        # 가벼운 SpecAugment (freq mask 1회, time mask 1회)
        F = 6; Tm = 8  # 작은 강도
        x_aug = x.copy()
        if x_aug.shape[0] > F:
            f0 = np.random.randint(0, x_aug.shape[0]-F+1)
            x_aug[f0:f0+F, :] = 0
        if x_aug.shape[1] > Tm:
            t0 = np.random.randint(0, x_aug.shape[1]-Tm+1)
            x_aug[:, t0:t0+Tm] = 0
        return x_aug

    def __getitem__(self, idx):
        mfcc = np.load(self.data[idx])  # [40, T]
        # pad/crop
        T = mfcc.shape[1]
        if T < self.max_len:
            pad = self.max_len - T
            mfcc = np.pad(mfcc, ((0, 0), (0, pad)), mode='constant')
        else:
            mfcc = mfcc[:, :self.max_len]

        if self.augment:
            mfcc = self.spec_augment(mfcc)

        x = torch.tensor(mfcc, dtype=torch.float32).unsqueeze(0)  # [1,40,T]
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y

# ===============================
# 2) Blocks
# ===============================
class Swish(nn.Module):
    def forward(self, x): return x * torch.sigmoid(x)

class SqueezeExcite(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(c, c // r, 1, bias=True), Swish(),
            nn.Conv2d(c // r, c, 1, bias=True), nn.Sigmoid()
        )
    def forward(self, x):
        w = self.fc(self.avg(x))
        return x * w

class DSConvBlock(nn.Module):
    """Depthwise-Separable Conv2d + BN + Swish + SE"""
    def __init__(self, cin, cout, k=3, stride=(1,1), use_se=True, p_drop=0.0):
        super().__init__()
        pad = k // 2
        self.depthwise = nn.Conv2d(cin, cin, k, stride=stride, padding=pad, groups=cin, bias=False)
        self.pointwise = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = Swish()
        self.se = SqueezeExcite(cout) if use_se else nn.Identity()
        self.drop = nn.Dropout2d(p_drop) if p_drop > 0 else nn.Identity()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.se(x)
        x = self.drop(x)
        return x

class AttentionPooling(nn.Module):
    """Mean + learned attention pooling (concat) -> returns [B, 2D]"""
    def __init__(self, in_dim, attn_dim=192):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(in_dim, attn_dim),
            nn.Tanh(),
            nn.Linear(attn_dim, 1)
        )
    def forward(self, x_seq):  # [B, T, D]
        mean = x_seq.mean(dim=1)           # [B, D]
        e = self.attn(x_seq)               # [B, T, 1]
        w = torch.softmax(e, dim=1)
        attn = (w * x_seq).sum(dim=1)      # [B, D]
        return torch.cat([mean, attn], dim=-1)  # [B, 2D]

# ===============================
# 3) Model (XL preset ≈ INT8 10MB)
# ===============================
class CNN_GRU_Attn_Model(nn.Module):
    """
    XL-10MB preset:
      - DS-Conv 채널: 64 -> 128 -> 192 -> 256 -> 320
      - 시간축 다운샘플: stride=(1,2) 두 번 → T/4
      - BiGRU: hidden=256, num_layers=3, bidirectional
      - AttentionPooling: attn_dim=192
      - Head: 1024 -> 512 -> num_classes
      - Dropout 0.30
    """
    def __init__(self, num_classes, p_drop=0.30):
        super().__init__()
        self.stem   = DSConvBlock(1,    64, k=3, stride=(1,1), use_se=True, p_drop=0.05)
        self.block1 = DSConvBlock(64,  128, k=3, stride=(1,2), use_se=True, p_drop=0.05)  # T/2
        self.block2 = DSConvBlock(128, 192, k=3, stride=(1,1), use_se=True, p_drop=0.05)
        self.block3 = DSConvBlock(192, 256, k=3, stride=(1,2), use_se=True, p_drop=0.05)  # T/4
        self.block4 = DSConvBlock(256, 320, k=3, stride=(1,1), use_se=True, p_drop=0.05)

        # 주파수 평균: ONNX 호환 위해 고정 연산 사용(AdaptiveAvgPool2d 미사용)
        # feature: [B,320,40,T/4] -> mean(freq) -> [B,320,1,T/4] -> [B,320,T/4] -> [B,T/4,320]
        self.gru = nn.GRU(
            input_size=320,
            hidden_size=256,
            num_layers=3,
            batch_first=True,
            bidirectional=True,
            dropout=0.25
        )  # 출력 [B, T/4, 512]

        self.attn_pool = AttentionPooling(in_dim=512, attn_dim=192)  # -> [B, 1024]
        self.head = nn.Sequential(
            nn.Dropout(p_drop),
            nn.Linear(1024, 512), Swish(),
            nn.Dropout(p_drop),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):  # x: [B,1,40,T]
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)            # [B,320,40,T/4]
        x = x.mean(dim=2, keepdim=True)  # freq 고정 평균 -> [B,320,1,T/4]
        x = x.squeeze(2)                 # [B,320,T/4]
        x = x.permute(0, 2, 1)           # [B,T/4,320]
        out, _ = self.gru(x)             # [B,T/4,512]
        pooled = self.attn_pool(out)     # [B,1024]
        return self.head(pooled)         # [B,num_classes]

# ===============================
# 4) EarlyStopping
# ===============================
class EarlyStopping:
    def __init__(self, patience=10):
        self.patience = patience
        self.best_acc = 0.0
        self.counter = 0
        self.should_stop = False
    def step(self, current_acc):
        if current_acc > self.best_acc + 1e-6:
            self.best_acc = current_acc
            self.counter = 0
        else:
            self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True

# ===============================
# 5) Train
# ===============================
def train():
    seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"✅ Using device: {device}")

    # ---- 경로 (네 환경) ----
    mfcc_dir = "C:/github/System/Voice_Emotion_classification/data/mfcc"
    train_csv = "C:/github/System/Voice_Emotion_classification/data/train.csv"
    val_csv   = "C:/github/System/Voice_Emotion_classification/data/val.csv"
    out_dir   = "C:/github/System/Voice_Emotion_classification/model"
    os.makedirs(out_dir, exist_ok=True)

    # ---- 데이터 ----
    train_set = MFCCDataset(mfcc_dir, train_csv, max_len=128, augment=True)
    val_set   = MFCCDataset(mfcc_dir, val_csv,   max_len=128, augment=False)
    # XL 모델은 메모리 사용량 증가 → 필요시 batch_size 32 → 16 조정
    train_loader = DataLoader(train_set, batch_size=32, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_set,   batch_size=32, shuffle=False, num_workers=0)

    # ---- 모델/옵티마/스케줄러 ----
    num_classes = len(train_set.label_map)
    model = CNN_GRU_Attn_Model(num_classes=num_classes, p_drop=0.30).to(device)

    n_params = count_parameters(model)
    fp32_mb, fp16_mb, int8_mb = estimate_model_sizes(n_params)
    print(f"🧮 Params: {n_params:,}  |  ~FP32 {fp32_mb:.2f} MB, FP16 {fp16_mb:.2f} MB, INT8 {int8_mb:.2f} MB")

    # 클래스 불균형 시 가중치 사용 예시 (없으면 None)
    class_weights = None
    # 예) pd.Series(train_labels).value_counts()로 계산해서 텐서로 구성
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    optimizer = optim.AdamW(model.parameters(), lr=8e-4, weight_decay=5e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=60, eta_min=1e-5)

    early_stopping = EarlyStopping(patience=10)
    best_state = None
    train_accs, val_accs = [], []

    max_epochs = 60
    for epoch in range(1, max_epochs + 1):
        # ---- train ----
        model.train()
        correct = total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            pred = logits.argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
        train_acc = correct / total if total > 0 else 0.0
        train_accs.append(train_acc)

        # ---- val ----
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                pred = logits.argmax(1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        val_acc = correct / total if total > 0 else 0.0
        val_accs.append(val_acc)

        scheduler.step()
        if val_acc > early_stopping.best_acc:
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        print(f"[Epoch {epoch:02d}] Train {train_acc:.2%} | Val {val_acc:.2%}")
        early_stopping.step(val_acc)
        if early_stopping.should_stop:
            print(f"🛑 Early stopping at epoch {epoch}")
            break

    # ---- save best ----
    best_pt = str(Path(out_dir) / "cnn_gru_attn_10mb.pt")
    torch.save(best_state, best_pt)
    print(f"✅ 모델 저장 완료: {best_pt}")

    # ---- plot curves ----
    plt.figure()
    plt.plot(train_accs, label='Train Acc')
    plt.plot(val_accs, label='Val Acc')
    plt.xlabel("Epoch"); plt.ylabel("Accuracy")
    plt.title("Train vs Val Accuracy (XL ~10MB INT8)")
    plt.legend(); plt.tight_layout(); plt.show()

    # ---- ONNX export (freq mean = 고정 연산, 동적축: B, T) ----
    try:
        onnx_path = str(Path(out_dir) / "cnn_gru_attn_10mb.onnx")
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        dummy = torch.randn(1, 1, 40, 128, device=device)
        torch.onnx.export(
            model, dummy, onnx_path,
            input_names=["mfcc"], output_names=["logits"],
            opset_version=17,
            dynamic_axes={"mfcc": {0: "B", 3: "T"}, "logits": {0: "B"}}
        )
        print(f"📦 ONNX 내보내기 완료: {onnx_path}")
    except Exception as e:
        print(f"ONNX 내보내기 스킵: {e}")

    # ---- Dynamic Quant (CPU 추론용) ----
    try:
        q_model = torch.quantization.quantize_dynamic(
            model.cpu(), {nn.GRU, nn.Linear}, dtype=torch.qint8
        )
        q_path = str(Path(out_dir) / "cnn_gru_attn_10mb_dynamic_int8.pth")
        torch.save(q_model.state_dict(), q_path)
        print(f"🧩 동적 양자화 가중치 저장: {q_path}")
    except Exception as e:
        print(f"동적 양자화 스킵: {e}")

# ===============================
# 6) Main
# ===============================
if __name__ == "__main__":
    train()
