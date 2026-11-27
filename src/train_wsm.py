#!/usr/bin/env python3
"""
══════════════════════════════════════════════════════════════════════
CodeLM-435M — 干净预训练 (WSM 调度器: warmup+stable 无衰减, 训练后跑 merge_checkpoints.py 融合)
══════════════════════════════════════════════════════════════════════

用法:
  python clean_pretrain/pretrain_train.py --mode offline --bin-data data/train.bin
  python clean_pretrain/pretrain_train.py --mode online --data-dir code_data
  python clean_pretrain/pretrain_train.py --mode offline --auto-resume
  python clean_pretrain/pretrain_train.py --mode offline --auto-resume --lr-override 3e-4
══════════════════════════════════════════════════════════════════════
"""

import os, sys, json, math, time, random, argparse, glob
from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional, Tuple

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


# ═══════════════════ 依赖检查 (Windows 兼容) ═══════════════════

def _check_deps():
    import importlib, subprocess
    deps = {"torch": "torch", "datasets": "datasets", "tokenizers": "tokenizers",
            "tqdm": "tqdm", "numpy": "numpy"}
    ok, missing = [], []
    for mod, pkg in deps.items():
        try:
            importlib.import_module(mod)
            ok.append(mod)
        except ImportError:
            missing.append((mod, pkg))
            print(f"[DEPS] Installing {pkg}...")
            cmd = [sys.executable, "-m", "pip", "install",
                   "-i", "https://pypi.tuna.tsinghua.edu.cn/simple", pkg]
            if sys.platform != "win32":
                cmd.insert(4, "--break-system-packages")
            subprocess.run(cmd, check=True)
            ok.append(mod)
    print(f"[DEPS] 已加载: {', '.join(ok)}")

_check_deps()

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

# ═══════════════════ 路径解析 ═══════════════════

CLEAN_PRETRAIN_DIR = Path(__file__).resolve().parent

print(f"[PATH] 脚本位置:   {Path(__file__).resolve()}")
print(f"[PATH] 本项目目录: {CLEAN_PRETRAIN_DIR}")


# ═══════════════════ 模型架构 (自包含) ═══════════════════

@dataclass
class ModelConfig:
    vocab_size: int = 32000
    d_model: int = 1024
    num_layers: int = 18
    num_heads: int = 16
    d_ff: int = 3840
    max_seq_len: int = 1024
    rope_theta: float = 500000.0
    dropout_rate: float = 0.0
    use_fp8: bool = False          # 线性层走 fp8（--fp8）；权重/优化器状态仍是 fp32

    @property
    def head_dim(self): return self.d_model // self.num_heads

    @property
    def num_params(self):
        emb = self.vocab_size * self.d_model
        per_layer = 4 * self.d_model**2 + 3 * self.d_model * self.d_ff + 4 * self.d_model
        return int(emb + self.num_layers * per_layer + self.d_model * self.vocab_size)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x.float() ** 2, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.scale


def precompute_rope_frequencies(dim: int, max_len: int, theta: float = 500000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_len).float()
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):
    B, T, H, D = x.shape
    cos = cos[:T, :].view(1, T, 1, D // 2)
    sin = sin[:T, :].view(1, T, 1, D // 2)
    x_rot = x.view(B, T, H, 2, D // 2)
    x_cos = x_rot[..., 0, :] * cos - x_rot[..., 1, :] * sin
    x_sin = x_rot[..., 1, :] * cos + x_rot[..., 0, :] * sin
    return torch.stack([x_cos, x_sin], dim=-2).reshape(B, T, H, D)


# ═══════════════════ FP8 线性层（可选，--fp8） ═══════════════════
# 本 build 的 torch._scaled_mm 只接受 TN 布局：mat1 (M,K) 行主序 + mat2 (K,N) 列主序。
# 三个 GEMM 因此各自需要不同布局的 fp8 张量（均为实测通过的形式）：
#   fwd   : y(M,N)  = _scaled_mm(xq(M,K),      Wq(N,K).t())
#   dgrad : dx(M,K) = _scaled_mm(dyq(M,N),     Wqt(K,N).t())      Wqt = Wq.t().contiguous()
#   wgrad : dW(N,K) = _scaled_mm(dytq(N,M),    Xtq(K,M).t())      dytq = dyq.t().contiguous()
# 量化统一在 bf16 域内做（不做 fp32 升精度；实测升精度会让 fp8 净亏），交给 torch.compile 融合。
# 转置不改 amax → 转置张量直接复用原 scale。权重不缓存：per-micro-batch 重量化实测只占 ~2.6% 耗时，
# 换来完全没有跨步状态（对 torch.compile 友好、也不破坏 resume）。
_FP8_LIMIT = 448.0


def _fp8_q(x):
    """bf16 张量 → (fp8_e4m3 张量, 去量化 scale)，per-tensor 动态缩放。"""
    amax = x.abs().amax().clamp(min=1e-12)
    inv = (_FP8_LIMIT / amax).to(torch.bfloat16)
    q = (x * inv).clamp(-_FP8_LIMIT, _FP8_LIMIT).to(torch.float8_e4m3fn)
    return q, (1.0 / inv).reshape(1).float()


class _FP8LinearFn(torch.autograd.Function):
    """fp8 前向 + fp8 反向（dgrad / wgrad）。所有 fp8 张量在图里只占 1 字节/元素。"""

    @staticmethod
    def forward(ctx, x, w, xq, xtq, wq, wqt, sx, sw):
        # xq (M,K) 行主序, wq (N,K) 行主序 → wq.t() 即 (K,N) 列主序
        y = torch._scaled_mm(xq, wq.t(), scale_a=sx, scale_b=sw,
                             out_dtype=torch.bfloat16)
        ctx.save_for_backward(xtq, wqt, sx, sw)
        return y

    @staticmethod
    def backward(ctx, dy):
        xtq, wqt, sx, sw = ctx.saved_tensors
        if not dy.is_contiguous():
            dy = dy.contiguous()
        dyq, sdy = _fp8_q(dy.to(torch.bfloat16))
        dytq = dyq.t().contiguous()                      # 复用 sdy（转置不改 amax）
        dx = torch._scaled_mm(dyq, wqt.t(), scale_a=sdy, scale_b=sw,
                              out_dtype=torch.bfloat16)   # (M,N)@(N,K)→(M,K)
        dw = torch._scaled_mm(dytq, xtq.t(), scale_a=sdy, scale_b=sx,
                              out_dtype=torch.bfloat16)   # (N,M)@(M,K)→(N,K)
        return dx, dw, None, None, None, None, None, None


class FP8Linear(nn.Linear):
    """nn.Linear 的直接替换：权重仍是 fp32 Parameter（形状/命名与 nn.Linear 一致，
    checkpoint 互认），只有 matmul 走 fp8。bias 不支持（本模型全体 bias=False）。"""

    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features, bias=False)
        self.use_fp8 = True

    def forward(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError(f"FP8Linear 期望最后一维 {self.in_features}, 得到 {tuple(x.shape)}")
        xb = x.to(torch.bfloat16) if x.dtype != torch.bfloat16 else x
        wb = self.weight.to(torch.bfloat16) if self.weight.dtype != torch.bfloat16 else self.weight
        if not xb.is_contiguous():
            xb = xb.contiguous()
        lead = xb.shape[:-1]
        x2 = xb.view(-1, xb.shape[-1])          # _scaled_mm 只吃 2D：(B*T, K)
        xq, sx = _fp8_q(x2)
        xtq = xq.t().contiguous()
        wq, sw = _fp8_q(wb)
        wqt = wq.t().contiguous()
        y = _FP8LinearFn.apply(x2, wb, xq, xtq, wq, wqt, sx, sw)
        return y.view(*lead, y.shape[-1])


def make_linear(in_features: int, out_features: int, use_fp8: bool):
    """建层工厂：--fp8 时返回 FP8Linear，否则标准 nn.Linear（bias=False）。"""
    if use_fp8:
        return FP8Linear(in_features, out_features)
    return nn.Linear(in_features, out_features, bias=False)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        H, D = config.num_heads, config.d_model
        self.qkv = make_linear(D, 3 * D, config.use_fp8)
        self.out_proj = make_linear(D, D, config.use_fp8)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        H = self.config.num_heads
        hd = self.config.head_dim
        qkv = self.qkv(x).view(B, T, H, 3, hd)
        q, k, v = qkv[..., 0, :], qkv[..., 1, :], qkv[..., 2, :]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        # dtype 统一（2026-09-22 修）：fp8 线性层固定输出 bf16，而 cos/sin 是 fp32 buffer，
        # apply_rope 里的乘法会把 q/k 类型提升成 fp32。训练循环有 autocast 拦着没问题，但
        # 验证路径（@torch.no_grad()，无 autocast）会让 q/k=fp32 撞上 v=bf16 → SDPA 报
        # "Expected query, key, and value to have the same dtype"。这里显式对齐到 v 的 dtype。
        dt = v.dtype
        q, k = q.to(dt), k.to(dt)
        q, k, v = q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(attn_out.transpose(1, 2).reshape(B, T, D))


class SwiGLUFFN(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate = make_linear(config.d_model, config.d_ff, config.use_fp8)
        self.up = make_linear(config.d_model, config.d_ff, config.use_fp8)
        self.down = make_linear(config.d_ff, config.d_model, config.use_fp8)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.d_model)
        self.ffn = SwiGLUFFN(config)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class CodeLLM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        cos, sin = precompute_rope_frequencies(config.head_dim, config.max_seq_len, config.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids):
        B, T = input_ids.shape
        x = self.embed(input_ids) * math.sqrt(self.config.d_model)
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
        return self.lm_head(self.final_norm(x))

# ═══════════════════ Tokenizer ═══════════════════

def load_tokenizer():
    """加载 tokenizer: 优先本项目, 回退旧版"""
    from tokenizers import Tokenizer
    candidates = [
        str(CLEAN_PRETRAIN_DIR / "tokenizer" / "tokenizer.json"),
    ]
    for i, tok_path in enumerate(candidates):
        tok = Path(tok_path)
        exists = tok.exists()
        print(f"[TOK] 候选{i+1}: {tok} (存在={exists}, 大小={tok.stat().st_size if exists else 'N/A'})")
        if exists and tok.is_file():
            tokenizer = Tokenizer.from_file(tok_path)
            vocab = tokenizer.get_vocab_size()
            specials = {t: tokenizer.token_to_id(t) for t in ["<s>", "</s>", "<unk>", "<pad>", "<eos>"]}
            print(f"[TOK] ✅ 加载: vocab={vocab}, specials={specials}")
            if tokenizer.token_to_id("<pad>") is None:
                tokenizer.add_special_tokens(["<pad>"])
                print(f"[TOK] ⚠️  已补加 <pad> token")
            return tokenizer
    raise FileNotFoundError(f"Tokenizer not found. Searched: {candidates}")

# ═══════════════════ 常量 ═══════════════════

DEFAULT_CKPT_DIR = CLEAN_PRETRAIN_DIR / "checkpoints_wsm"
IS_WINDOWS = sys.platform == "win32"
print(f"[ENV] 平台: {'Windows' if IS_WINDOWS else 'Linux/Mac'}, Python: {sys.version.split()[0]}")


# ═══════════════════ Windows 兼容: LATEST.txt 替代 symlink ═══════════════════

def _set_latest_link(ckpt_base: Path, target_name: str):
    latest_file = ckpt_base / "LATEST.txt"
    if IS_WINDOWS:
        latest_file.write_text(target_name)
        print(f"[LATEST] Windows: LATEST.txt → {target_name}")
    else:
        latest_link = ckpt_base / "latest"
        if latest_link.exists() or latest_link.is_symlink():
            latest_link.unlink()
        latest_link.symlink_to(target_name, target_is_directory=True)
        print(f"[LATEST] Linux: symlink latest → {target_name}")


def _read_latest_link(ckpt_base: Path) -> Optional[str]:
    if not IS_WINDOWS:
        latest_link = ckpt_base / "latest"
        if latest_link.is_symlink() or latest_link.exists():
            try:
                return os.readlink(str(latest_link))
            except Exception:
                pass
    latest_file = ckpt_base / "LATEST.txt"
    if latest_file.exists():
        return latest_file.read_text().strip()
    return None


# ═══════════════════ 训练状态 (含数据位置) ═══════════════════

@dataclass
class DataPosition:
    source_type: str = ""
    file_index: int = 0
    files_total: int = 0
    rows_skipped: int = 0
    bin_path: str = ""
    token_offset: int = 0

    def to_dict(self) -> dict: return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "DataPosition":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class TrainingState:
    step: int = 0
    total_tokens: int = 0
    epoch: int = 0
    best_val_loss: float = float("inf")
    max_tokens: int = 0
    round_start_tokens: int = 0  # cumulative tokens at start of current round (for multi-dataset sequential training)
    data_position: DataPosition = None

    def __post_init__(self):
        if self.data_position is None:
            self.data_position = DataPosition()

    def to_dict(self) -> dict:
        d = asdict(self)
        d["data_position"] = self.data_position.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TrainingState":
        dp = d.pop("data_position", {})
        state = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        if dp:
            state.data_position = DataPosition.from_dict(dp)
        return state


# ═══════════════════ Checkpoint I/O ═══════════════════

def save_checkpoint(model, optimizer, scheduler, config, state: TrainingState, path: Path):
    import shutil
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)

    sd = model.state_dict()
    # torch.compile 保存时 state_dict 的 key 带 _orig_mod. 前缀，剥离以保证 checkpoint 干净可加载
    sd = {k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k: v for k, v in sd.items()}
    ckpt = {
        "model": sd,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler else None,
        "config": vars(config),
        "training_state": state.to_dict(),
        "timestamp": datetime.now().isoformat(),
    }
    t0 = time.time()
    torch.save(ckpt, tmp / "checkpoint.pt", _use_new_zipfile_serialization=False)
    save_time = time.time() - t0

    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
    tmp.rename(path)

    file_size = (path / "checkpoint.pt").stat().st_size / 1e9
    dp = state.data_position
    pos_info = f"file#{dp.file_index}" if dp.source_type == "parquet" else f"tok={dp.token_offset:,}"
    print(f"💾 Ckpt: {path.name} | step={state.step} | "
          f"tokens={state.total_tokens/1e9:.2f}B | pos={pos_info} | "
          f"{file_size:.2f}GB | save={save_time:.1f}s")


def load_checkpoint(path, device="cpu") -> Tuple[nn.Module, ModelConfig, dict, dict, TrainingState]:
    path = Path(path)
    ckpt_file = path / "checkpoint.pt" if path.is_dir() else path
    file_size = ckpt_file.stat().st_size / 1e9
    print(f"[LOAD] {ckpt_file} ({file_size:.2f}GB)")
    ckpt = torch.load(str(ckpt_file), map_location=device, weights_only=False)

    config = ModelConfig()
    if "config" in ckpt and ckpt["config"]:
        for k, v in ckpt["config"].items():
            if hasattr(config, k):
                setattr(config, k, v)
    print(f"[LOAD] 架构: d_model={config.d_model}, layers={config.num_layers}, "
          f"heads={config.num_heads}, d_ff={config.d_ff}")

    model = CodeLLM(config)
    sd = ckpt["model"]
    # 兼容旧的带 _orig_mod. 前缀的 checkpoint（torch.compile 保存时产生）
    if any(k.startswith("_orig_mod.") for k in sd):
        sd = {k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k: v for k, v in sd.items()}
    model.load_state_dict(sd)

    state = TrainingState.from_dict(ckpt.get("training_state", {}))
    print(f"[LOAD] 训练状态: step={state.step}, tokens={state.total_tokens/1e9:.2f}B, "
          f"best_val={state.best_val_loss:.4f}")
    return model, config, ckpt.get("optimizer"), ckpt.get("scheduler"), state


def find_latest_ckpt(base_dir=None):
    if base_dir is None:
        base_dir = DEFAULT_CKPT_DIR
    base_dir = Path(base_dir)
    print(f"[FIND] 搜索 checkpoint: {base_dir} (存在={base_dir.exists()})")
    if not base_dir.exists():
        print("[FIND] 目录不存在, 无 checkpoint")
        return None

    target_name = _read_latest_link(base_dir)
    if target_name:
        target = base_dir / target_name
        print(f"[FIND] 指针指向: {target_name} (存在={target.exists()})")
        if target.exists() and (target / "checkpoint.pt").exists():
            print(f"[FIND] ✅ 找到: {target}")
            return target

    # 收集所有有 checkpoint.pt 的目录（含 run_*/step_* 嵌套）
    candidates = []

    def _scan_dir(d: Path, depth=0):
        if depth > 2:
            return
        for child in sorted(d.iterdir()):
            if child.is_dir():
                ckpt_file = child / "checkpoint.pt"
                if ckpt_file.exists():
                    try:
                        parts = child.name.split("_")
                        step = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
                        candidates.append((step, child))
                    except (IndexError, ValueError):
                        pass
                _scan_dir(child, depth + 1)

    _scan_dir(base_dir)
    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        best_step, best_dir = candidates[0]
        print(f"[FIND] ✅ 扫描发现 {len(candidates)} 个, 最新: step_{best_step} ({best_dir})")
        return best_dir
    print("[FIND] ❌ 未找到 checkpoint")
    return None


# ═══════════════════ 数据加载器 ═══════════════════

def create_online_dataloader(data_dir, tokenizer, state: DataPosition, seq_len=1024):
    import pyarrow.parquet as pq
    import threading, queue
    from pretrain_data import (
        check_l1_framework, check_l2_python2, check_l3_config,
        check_l4_tests, compute_quality_metrics, check_l6_autogen,
    )

    parquet_files = sorted(glob.glob(os.path.join(data_dir, "*.parquet")))
    total_files = len(parquet_files)
    if state.file_index > 0:
        print(f"[DATA] ⏭️  跳过前 {state.file_index}/{total_files} 个 parquet 文件")
        parquet_files = parquet_files[state.file_index:]
    state.files_total = total_files

    if not parquet_files:
        raise FileNotFoundError(f"无 parquet 文件: {data_dir}")
    print(f"[DATA] 在线模式: {len(parquet_files)} 个文件 (总共 {total_files}, 从 #{state.file_index} 开始)")
    print(f"[DATA] 过滤: L1-L6 (与 pretrain_data.py 一致)")

    q = queue.Queue(maxsize=3)
    stop = threading.Event()
    filter_stats = {"total": 0, "passed": 0, "rejected": 0}

    def reader():
        batch = []
        for pf in parquet_files:
            if stop.is_set(): break
            try:
                table = pq.read_table(pf)
                path_col = table.column("path")
                content_col = table.column("content")
                for i in range(len(table)):
                    if stop.is_set(): break
                    try:
                        if not str(path_col[i].as_py()).endswith(".py"): continue
                        code = str(content_col[i].as_py())
                        if len(code) < 50: continue
                        filter_stats["total"] += 1
                        bad = False
                        for check in [check_l1_framework, check_l2_python2,
                                       check_l3_config, check_l4_tests]:
                            is_bad, _ = check(code)
                            if is_bad: bad = True; break
                        if bad: filter_stats["rejected"] += 1; continue
                        passed, _ = compute_quality_metrics(code)
                        if not passed: filter_stats["rejected"] += 1; continue
                        is_bad, _ = check_l6_autogen(code)
                        if is_bad: filter_stats["rejected"] += 1; continue
                        filter_stats["passed"] += 1
                        batch.append(code)
                        if len(batch) >= 128:
                            q.put(batch); batch = []
                    except Exception:
                        continue
            except Exception as e:
                print(f"  ⚠️  {Path(pf).name}: {e}")
        if batch and not stop.is_set():
            q.put(batch)
        q.put(None)
        s = filter_stats
        print(f"[DATA] 过滤统计: total={s['total']}, passed={s['passed']} "
              f"({s['passed']/max(s['total'],1)*100:.1f}%), rejected={s['rejected']}")

    t = threading.Thread(target=reader, daemon=True)
    t.start()

    buffer = []
    total = 0

    def gen():
        nonlocal total
        pbar = tqdm(desc="Online", unit="tok", unit_scale=True)
        while True:
            batch = q.get()
            if batch is None: break
            for enc in tokenizer.encode_batch(batch):
                buffer.extend(enc.ids)
                while len(buffer) >= seq_len + 1:
                    chunk = buffer[:seq_len + 1]
                    buffer = buffer[seq_len:]
                    x = torch.tensor(chunk[:-1], dtype=torch.long)
                    y = torch.tensor(chunk[1:], dtype=torch.long)
                    total += seq_len
                    pbar.update(seq_len)
                    yield x, y
        pbar.close()
        print(f"[DATA] 在线数据流结束: {total:,} tokens")

    return gen(), state.files_total


def create_lang_only_online_dataloader(data_dirs, tokenizer, state, seq_len=1024,
                                        min_chars=50, shuffle=True):
    """仅语言过滤(保留 .py) + 多数据目录 + shuffle + 流式在线 tokenize。
    不做 L1-L6 —— 用于「公平的 nofilter 对比基线」：只剔除其它语言，
    其余质量过滤一律不加。列名自适应 path / max_stars_repo_path。
    data_dirs: 目录列表(或逗号分隔字符串)。"""
    import pyarrow.parquet as pq
    import threading, queue, random
    if isinstance(data_dirs, str):
        data_dirs = [d.strip() for d in data_dirs.split(",") if d.strip()]
    parquet_files = []
    for d in data_dirs:
        parquet_files += sorted(glob.glob(os.path.join(d, "*.parquet")))
    total_files = len(parquet_files)
    if state.file_index > 0:
        parquet_files = parquet_files[state.file_index:]
    state.files_total = total_files
    if not parquet_files:
        raise FileNotFoundError(f"无 parquet 文件: {data_dirs}")
    print(f"[DATA] lang-only 在线模式: {len(parquet_files)}/{total_files} 文件, "
          f"仅语言过滤(.py) + ≥{min_chars}字符, shuffle={shuffle}")

    q = queue.Queue(maxsize=3)
    stop = threading.Event()

    def strip_meta(code):
        """剥离 star_coder 的 <reponame> / <gh_stars> / <filename> 元数据前缀"""
        out = []
        for ln in code.split("\n"):
            ls = ln.strip()
            if ls.startswith("<reponame>") or ls.startswith("<gh_stars>") or ls.startswith("<filename>"):
                rest = ls[ls.find(">") + 1:].lstrip()
                if rest:
                    out.append(rest)
                continue
            out.append(ln)
        return "\n".join(out)

    def reader():
        batch = []
        file_list = list(parquet_files)
        if shuffle:
            random.shuffle(file_list)
        for pf in file_list:
            if stop.is_set():
                break
            try:
                table = pq.read_table(pf)
                cols = table.column_names
                pcol = "path" if "path" in cols else (
                    "max_stars_repo_path" if "max_stars_repo_path" in cols else None)
                ccol = table.column("content")
                idxs = list(range(len(table)))
                if shuffle:
                    random.shuffle(idxs)
                for i in idxs:
                    if stop.is_set():
                        break
                    try:
                        # 语言过滤：只用 path 列判断是否 Python
                        if pcol is not None and not str(table.column(pcol)[i].as_py()).endswith(".py"):
                            continue
                        code = str(ccol[i].as_py())
                        # 剥离 star_coder 的 <reponame>/<gh_stars>/<filename> 元数据前缀
                        code = strip_meta(code)
                        if len(code) < min_chars:
                            continue
                        batch.append(code)
                        if len(batch) >= 128:
                            q.put(batch)
                            batch = []
                    except Exception:
                        continue
            except Exception as e:
                print(f"  ⚠️  {Path(pf).name}: {e}")
        if batch and not stop.is_set():
            q.put(batch)
        q.put(None)

    t = threading.Thread(target=reader, daemon=True)
    t.start()

    buffer = []
    total = 0

    def gen():
        nonlocal total
        pbar = tqdm(desc="LangOnly", unit="tok", unit_scale=True)
        while True:
            batch = q.get()
            if batch is None:
                break
            for enc in tokenizer.encode_batch(batch):
                buffer.extend(enc.ids)
                while len(buffer) >= seq_len + 1:
                    chunk = buffer[:seq_len + 1]
                    buffer[:] = buffer[seq_len:]
                    x = torch.tensor(chunk[:-1], dtype=torch.long)
                    y = torch.tensor(chunk[1:], dtype=torch.long)
                    total += seq_len
                    pbar.update(seq_len)
                    yield x, y
        pbar.close()
        print(f"[DATA] lang-only 在线数据流结束: {total:,} tokens")

    return gen(), state.files_total


def create_offline_dataloader(bin_path, seq_len=1024, start_offset=0, max_tokens=None):
    bin_path = Path(bin_path)
    if not bin_path.exists():
        raise FileNotFoundError(f".bin 不存在: {bin_path}")

    file_gb = bin_path.stat().st_size / 1e9
    meta_path = bin_path.parent / f"{bin_path.stem}_meta.json"
    total_str = "?"
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        total_str = f"{meta['total_tokens']/1e9:.2f}B"
    usable_chunks = (int(bin_path.stat().st_size / 2) - start_offset) // (seq_len + 1)
    print(f"[DATA] 离线模式: {bin_path} ({file_gb:.2f}GB, {total_str} tokens)")
    print(f"[DATA] start_offset={start_offset:,}, max_tokens={max_tokens}, "
          f"可用chunks≈{usable_chunks:,}")

    data = np.memmap(str(bin_path), dtype=np.uint16, mode='r')
    chunk_size = seq_len + 1
    total_chunks = len(data) // chunk_size

    def gen():
        start_chunk = start_offset // seq_len
        yielded = 0
        pbar = tqdm(total=None, desc="Offline", unit="tok", unit_scale=True)
        for i in range(start_chunk, total_chunks):
            if max_tokens and yielded >= max_tokens: break
            offset = i * chunk_size
            chunk = data[offset:offset + chunk_size]
            x = torch.tensor(chunk[:seq_len], dtype=torch.long)
            y = torch.tensor(chunk[1:seq_len + 1], dtype=torch.long)
            yielded += seq_len
            pbar.update(seq_len)
            yield x, y
        pbar.close()
        print(f"[DATA] 离线数据流结束: {yielded:,} tokens")

    return gen()


# ═══════════════════ 评估 ═══════════════════

@torch.no_grad()
def evaluate_on_val(model, val_bin_path, config, device, seq_len=1024, max_batches=250, pad_id=0):
    model.eval()
    if not Path(val_bin_path).exists():
        model.train()
        return None

    data = np.memmap(str(val_bin_path), dtype=np.uint16, mode='r')
    chunk_size = seq_len + 1
    total_chunks = len(data) // chunk_size
    n_eval = min(total_chunks, max_batches)

    # 每次随机采样 250 批, 覆盖全 val bin (不固定, 避免固定样本的系统性偏差)
    chunk_indices = np.random.choice(total_chunks, size=n_eval, replace=False)
    chunk_indices.sort()  # 顺序读, 对 memmap 缓存友好

    total_loss = 0.0
    total_tokens = 0
    # 与训练保持一致：验证同样在 bf16 autocast 下跑（2026-09-22 修）。
    # 否则 fp8 线性层输出 bf16 与 fp32 的 RoPE/残差流混用，会触发 SDPA dtype 不匹配而崩。
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in chunk_indices:
            offset = i * chunk_size
            chunk = data[offset:offset + chunk_size]
            x = torch.tensor(chunk[:seq_len], dtype=torch.long).unsqueeze(0).to(device)
            y = torch.tensor(chunk[1:seq_len + 1], dtype=torch.long).unsqueeze(0).to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, config.vocab_size), y.view(-1), ignore_index=pad_id)
            n_tok = (y != pad_id).sum().item()
            total_loss += loss.item() * n_tok
            total_tokens += n_tok

    model.train()
    return total_loss / max(total_tokens, 1)


# ═══════════════════ 训练日志 ═══════════════════

def save_training_log(log_path, step, total_tokens, loss, lr, grad_norm,
                      elapsed, tok_per_sec, val_loss=None, data_pos=""):
    log_path = Path(log_path)
    headers = "step,total_tokens,loss,lr,grad_norm,val_loss,elapsed_s,tok_per_sec,data_pos\n"
    if not log_path.exists():
        with open(log_path, "w") as f:
            f.write(headers)
    vl = f"{val_loss:.6f}" if val_loss is not None else ""
    with open(log_path, "a") as f:
        f.write(f"{step},{total_tokens},{loss:.6f},{lr:.2e},{grad_norm:.4f},"
                f"{vl},{elapsed:.1f},{tok_per_sec:.0f},{data_pos}\n")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ═══════════════════ 主训练循环 ═══════════════════

def run_training(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print(f"🖥️  Device: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
        print(f"   BF16: {'✅' if torch.cuda.is_bf16_supported() else '❌'}")
        print(f"   PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}")
    print("=" * 60)

    set_seed(args.seed)

    # ── Checkpoint & Log 目录 ──
    ckpt_base = Path(args.ckpt_dir) if args.ckpt_dir else DEFAULT_CKPT_DIR
    ckpt_base.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir) if hasattr(args, 'log_dir') and args.log_dir else Path.cwd()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "training_log.csv"
    print(f"[INIT] Checkpoint 根目录: {ckpt_base}")
    print(f"[INIT] 日志目录:         {log_dir}")
    print(f"[INIT] 训练日志:         {log_path}")

    # ── 停止文件（与 run_1b_fp8_watchdog.bat 的 STOP_TRAINING 约定同一路径）──
    # 2026-09-27: 以前只有 watchdog 会看这个文件，而且是在训练自己退出之后 —— 放文件停不了训练。
    stop_file = getattr(args, "stop_file", None)
    if stop_file:
        print(f"[STOP] 停止文件路径:      {stop_file}")
        if os.path.exists(stop_file):
            print(f"[STOP] ⚠️  启动时该文件已存在 —— 训练将在第一个检查点（第 10 步）干净退出")
            print(f"[STOP]     想继续训练请先删掉它")

    # ── 模型 ──
    config = ModelConfig(d_model=args.d_model, num_layers=args.num_layers,
                         num_heads=args.num_heads, d_ff=args.d_ff)
    config.max_seq_len = args.seq_len
    config.dropout_rate = args.dropout
    config.use_fp8 = bool(getattr(args, "fp8", False))

    model = CodeLLM(config).to(device)

    # ═══════════════════ 性能优化 (带兼容性检测) ═══════════════════

    cc_major = torch.cuda.get_device_capability(0)[0]

    # 1. TF32: sm_80 (Ampere) 及以上支持
    #    sm_120 (RTX 5090) ✅ — Blackwell 消费级完全支持
    if cc_major >= 8:
        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.allow_tf32 = True
        print(f"[PERF] 🔧 TF32 已启用 (sm_{cc_major}0, ~+10-15%)")
    else:
        print(f"[PERF] ⚠️  TF32 不可用 (需要 sm_80+)")

    # 2. torch.compile: 优先 Inductor (需 Triton), 回退 CUDA Graphs (无需 Triton)
    compile_ok = False
    compile_msg = ""
    if args.compile_mode == "none":
        compile_msg = "已禁用 (--compile-mode none, eager 模式)"
    elif hasattr(torch, 'compile'):
        try:
            import triton
            # sm_120 (RTX 5090) workaround: BF16 autocast fusion bug (#191433)
            # max_fusion_size=1 太保守 (无融合=无加速), 2-3 绕过 bug 三合一
            if cc_major >= 12:
                torch._inductor.config.max_fusion_size = 2
                print(f"[PERF] ⚠️  sm_120 workaround: max_fusion_size=2 (BF16 fusion bug, ~10-20%)")
            model = torch.compile(model, mode=args.compile_mode)
            compile_ok = True
            compile_msg = f"Inductor ({args.compile_mode}, ~+15-25%)"
        except ImportError:
            # 无 Triton: 回退到 CUDA Graphs 后端
            try:
                model = torch.compile(model, backend="cudagraphs")
                compile_ok = True
                compile_msg = "CUDA Graphs (无Triton, ~+5-10%)"
            except Exception as e2:
                compile_msg = f"跳过: Triton不可用, cudagraphs也失败 ({e2})"
        except Exception as e:
            compile_msg = f"跳过: {e}"
    else:
        compile_msg = "PyTorch < 2.0"

    if compile_ok:
        print(f"[PERF] 🔧 torch.compile 已启用: {compile_msg} (sm_{cc_major}0)")
    else:
        print(f"[PERF] ⚠️  torch.compile {compile_msg}")
    compile_enabled = compile_ok  # for warmup check later

    n_params = sum(p.numel() for p in model.parameters())
    est_params = config.num_params
    print(f"\n📐 架构: {n_params:,} params ({n_params/1e6:.1f}M), 估算={est_params/1e6:.1f}M")
    print(f"   d_model={config.d_model}  layers={config.num_layers}  "
          f"heads={config.num_heads}  d_ff={config.d_ff}")
    print(f"   seq_len={config.max_seq_len}  vocab={config.vocab_size}  "
          f"dropout={config.dropout_rate}")
    print(f"   精度: {'FP8 线性层 (fp32 权重/优化器状态, per-tensor 动态缩放)' if config.use_fp8 else 'bf16 autocast'}")

    eff_batch = args.batch_size * args.grad_accum
    per_step_tok = args.batch_size * args.seq_len
    per_optim_tok = per_step_tok * args.grad_accum
    print(f"\n⚙️  训练参数:")
    print(f"   BS={args.batch_size} × GA={args.grad_accum} → 有效批量={eff_batch}")
    print(f"   每forward: {per_step_tok:,} tok  每optimizer step: {per_optim_tok:,} tok")
    print(f"   LR={args.lr:.1e}  warmup={args.warmup_steps}步  T_max={args.t_max}")
    print(f"   weight_decay={args.weight_decay}  grad_clip={args.grad_clip}")
    if args.max_tokens:
        est_steps = args.max_tokens // per_optim_tok
        print(f"   目标 {args.max_tokens/1e9:.1f}B → 约 {est_steps:,} 步")
        # Rough ETA based on RTX 5090 ~43K tok/s
        # 吞吐估算值：仅用于开跑前打印 ETA，不参与训练。1B/fp8/bs6 实测 ~30k tok/s
        # （435M-v2 当时这里是硬编码 43000；1B 沿用旧值会把 ETA 估算偏低约 30%）
        est_hrs = (args.max_tokens / (30000 if getattr(args, "fp8", False) else 21000)) / 3600
        print(f"   预计 {est_hrs:.0f} 小时 (~{est_hrs/24:.1f} 天)")

    # ── Resume ──
    state = TrainingState()
    if args.max_tokens:
        state.max_tokens = args.max_tokens
    start_step = 0
    start_tokens = 0

    resume_path = None
    if args.auto_resume:
        latest = find_latest_ckpt(ckpt_base)
        if latest:
            resume_path = str(latest)
        else:
            print("[INIT] 无已有 checkpoint，从头训练")
    elif args.resume:
        resume_path = args.resume

    if resume_path:
        model, loaded_config, opt_state, sched_state, state = load_checkpoint(resume_path, device)
        model = model.to(device)  # 确保模型在正确的设备上

        # 架构参数: checkpoint 为准
        structural = ["d_model", "num_layers", "num_heads", "d_ff"]
        for k in structural:
            ckpt_val = getattr(loaded_config, k, None)
            cli_val = getattr(args, k, None)
            if cli_val is not None and ckpt_val is not None and cli_val != ckpt_val:
                print(f"[RESUME] ⚠️  --{k}={cli_val} != ckpt({ckpt_val}), 使用 checkpoint 值")
                setattr(config, k, ckpt_val)
        config.max_seq_len = args.seq_len
        config.dropout_rate = args.dropout

        # 精度：模型已按 checkpoint 的 config 建好 → 以 checkpoint 为准，不一致必须说出来
        ck_fp8 = bool(getattr(loaded_config, "use_fp8", False))
        cli_fp8 = bool(getattr(args, "fp8", False))
        if ck_fp8 != cli_fp8:
            print(f"[RESUME] ⚠️  --fp8={cli_fp8} != ckpt(use_fp8={ck_fp8})；按 checkpoint 走，"
                  f"本次实际精度 = {'fp8' if ck_fp8 else 'bf16'}")
        config.use_fp8 = ck_fp8
        start_step = state.step
        start_tokens = state.total_tokens
        # Restore max_tokens from checkpoint if not overridden on CLI
        if state.max_tokens and not args.max_tokens:
            args.max_tokens = state.max_tokens
        print(f"[RESUME] step={start_step}, tokens={start_tokens/1e9:.2f}B")
        dp = state.data_position
        print(f"[RESUME] 数据位置: type={dp.source_type}, "
              f"file_idx={dp.file_index}/{dp.files_total}, "
              f"bin_path={dp.bin_path}, token_offset={dp.token_offset:,}")

    else:
        print("[INIT] 从头训练 (无 resume)")
        sched_state = None
        opt_state = None

    # ═══════════════ torch.compile 重新应用（resume 会替换 model 为未编译新对象）═══════════════
    if compile_enabled and resume_path:
        try:
            import triton
            model = torch.compile(model, mode=args.compile_mode)
            print(f"[PERF] 🔧 torch.compile ({args.compile_mode}) 已重新应用到 resume 后的模型")
        except ImportError:
            try:
                model = torch.compile(model, backend="cudagraphs")
                print("[PERF] 🔧 torch.compile (cudagraphs) 已重新应用到 resume 后的模型")
            except Exception as e:
                print(f"[PERF] ⚠️ resume 后重新编译失败: {e}")
        except Exception as e:
            print(f"[PERF] ⚠️ resume 后重新编译失败: {e}")

    # ── Optimizer (必须在 resume/compile 之后创建，引用最终 model 的参数) ──
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                   betas=(args.beta1, args.beta2),
                                   weight_decay=args.weight_decay)
    if resume_path and opt_state is not None and not args.reset_optimizer:
        try:
            optimizer.load_state_dict(opt_state)
            print("[RESUME] 📂 Optimizer 状态已恢复")
        except Exception as e:
            print(f"[RESUME] ⚠️  Optimizer 不兼容: {e}")
    elif resume_path and args.reset_optimizer:
        print("[RESUME] 🔄 重建 optimizer (不加载旧状态)")

    # ── Scheduler ──
    # Apply lr_override BEFORE scheduler creation so base_lrs are correct
    if args.lr_override is not None:
        for pg in optimizer.param_groups:
            pg["lr"] = args.lr_override
        print(f"[RESUME] 🔧 LR override: {args.lr_override:.2e}")

    # 用 initial_lr（稳定峰值，checkpoint 持久保存、cooldown 不会改）而非当前 lr：
    # resume 时当前 lr 可能已是 cooldown/decay 后的值，会污染 cooldown 倍率（final_lr/active_lr）
    active_lr = optimizer.param_groups[0].get("initial_lr", optimizer.param_groups[0]["lr"])
    eta_min = active_lr * args.eta_min_factor

    if args.lr_schedule == "wsd":
        # WSD: Warmup-Stable-Decay
        # If max_tokens is set, compute total_steps from it; otherwise use t_max
        per_optim_tok = args.batch_size * args.seq_len * args.grad_accum
        if args.total_tokens:
            # 全局总 tokens（三数据集总和）→ LR 调度区间跨轮一致（连贯性）
            total_steps = args.total_tokens // per_optim_tok
        elif args.max_tokens:
            total_steps = args.max_tokens // per_optim_tok
        elif args.max_steps:
            total_steps = args.max_steps
        else:
            total_steps = args.t_max

        warmup = args.warmup_steps
        stable_steps = int(total_steps * (1.0 - args.wsd_decay_fraction)) - warmup
        decay_steps = total_steps - warmup - stable_steps

        # ── 尾部线性衰减 + 保持（本项目配方）─────────────────────────────
        #   从倒数 --lr-decay-start-frac 处开始，线性把 LR 从 active_lr 降到 --final_lr；
        #   在倒数 --lr-decay-hold-frac 处降到位，之后保持 --final-lr 到结束。
        #   默认 0.10 / 0.05 + final_lr=1e-4 → step 567,881 处 2.5e-4 → step 599,430 处 1e-4 → 保持。
        #   （替代 435M-v2 那次"另起一段跑 1e-4"的手工收尾，单次运行即可完成）
        tail_decay_on = args.lr_decay_start_frac > 0 and args.final_lr_steps <= 0
        d_start = total_steps * (1.0 - args.lr_decay_start_frac)
        d_end = total_steps * (1.0 - args.lr_decay_hold_frac)
        floor_mult = args.final_lr / max(active_lr, 1e-12)

        def wsd_lambda(step):
            if step < warmup:
                return (step + 1) / max(warmup, 1)
            elif tail_decay_on:
                if step >= d_end:
                    return floor_mult
                if step >= d_start:
                    t = (step - d_start) / max(d_end - d_start, 1e-9)
                    return 1.0 - t * (1.0 - floor_mult)
                return 1.0
            elif args.final_lr_steps > 0 and step >= total_steps - args.final_lr_steps:
                # 最后 final_lr_steps 步：LR 降到 final_lr（cooldown）
                return args.final_lr / max(active_lr, 1e-12)
            elif step < warmup + stable_steps:
                return 1.0
            elif decay_steps <= 0:
                # ⚠️ 无衰减模式 (wsd-decay-fraction=0.0): decay_steps=0, 无 decay 阶段。
                # 训练步数超过 stable 终点时保持 LR 恒定, 否则 progress 爆炸 → LR 负值 → NaN
                # (2026-09-08 修复: 曾因 bs=12 重算 total_steps=366210, step 370000 越界,
                #  progress=(370000-500-365710)/1=3790, λ=1-3790*0.9=-3410 → LR=-0.85 → NaN)
                return 1.0
            else:
                progress = (step - warmup - stable_steps) / decay_steps
                return 1.0 - progress * (1.0 - args.eta_min_factor)

        # Determine last_epoch:
        # - Reset optimizer → fresh WSD cycle from beginning
        # - Normal resume (no reset): load_state_dict will set it correctly
        # - Fallback: align with training step
        if args.reset_optimizer:
            init_epoch = warmup - 1  # fresh start
        elif resume_path and sched_state is not None:
            init_epoch = warmup - 1  # placeholder, load_state_dict overwrites
        else:
            # If start_step > warmup, we're in stable/decay phase
            init_epoch = max(warmup - 1, start_step)

        # PyTorch >= 2.x requires initial_lr in param_groups when last_epoch >= 0
        for pg in optimizer.param_groups:
            if 'initial_lr' not in pg:
                pg['initial_lr'] = pg['lr']

        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, wsd_lambda, last_epoch=init_epoch)
        print(f"[INIT] 📉 WSD schedule: warmup={warmup}, stable={stable_steps}, "
              f"decay={decay_steps}, total={total_steps}")
        if tail_decay_on:
            print(f"[INIT]   LR: {active_lr:.1e} 稳定到 step {int(d_start)} "
                  f"(倒数 {args.lr_decay_start_frac:.0%}) → 线性降到 {args.final_lr:.1e} 于 step {int(d_end)} "
                  f"(倒数 {args.lr_decay_hold_frac:.0%}) → 保持到 {total_steps}")
        else:
            print(f"[INIT]   LR: {active_lr:.1e} → {eta_min:.1e} "
                  f"(stable={active_lr:.1e} for {stable_steps} steps)")
        if args.final_lr_steps > 0:
            print(f"[INIT]   🔻 Cooldown: 最后 {args.final_lr_steps} 步 LR={args.final_lr:.1e} "
                  f"(从 step {max(0, total_steps - args.final_lr_steps)} 起)")

        if resume_path and not args.reset_optimizer and sched_state is not None:
            try:
                scheduler.load_state_dict(sched_state)
                print("[RESUME] 📈 WSD scheduler 已恢复")
            except Exception as e:
                print(f"[RESUME] ⚠️  WSD scheduler 不兼容: {e}")
    else:
        # Cosine annealing
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.t_max, eta_min=eta_min)
        print(f"[INIT] 📉 Cosine schedule: T_max={args.t_max}, "
              f"LR: {active_lr:.1e} → {eta_min:.1e}")

        if resume_path and not args.reset_optimizer and sched_state is not None:
            try:
                scheduler.load_state_dict(sched_state)
                print("[RESUME] 📈 Scheduler 已恢复 (LR 曲线继续)")
            except Exception as e:
                print(f"[RESUME] ⚠️  Scheduler 不兼容: {e}")

    # ── Dtype ──
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    amp_enabled = (dtype == torch.bfloat16)
    print(f"[INIT] dtype={dtype}, AMP={'✅' if amp_enabled else '❌'}")

    # ── Tokenizer ──
    tokenizer = load_tokenizer()
    pad_id = tokenizer.token_to_id("<pad>") or 0
    print(f"[INIT] pad_id={pad_id}, vocab={tokenizer.get_vocab_size()}")

    # ── 验证集 ──
    if args.val_bin:
        val_exists = Path(args.val_bin).exists()
        print(f"[INIT] 验证集: {args.val_bin} (存在={val_exists})")
        if val_exists:
            print(f"[INIT]   eval 间隔: 每 {args.eval_every} step")

    # ── 训练数据 ──
    print(f"\n[INIT] 模式: {args.mode}")
    if args.mode == "online":
        if getattr(args, "nofilter_lang_only", False):
            if not args.data_dir:
                print("❌ online lang-only 模式需要 --data-dir(可逗号分隔多目录)")
                return 1
            data_gen, n_files = create_lang_only_online_dataloader(
                data_dirs=args.data_dir, tokenizer=tokenizer,
                state=state.data_position, seq_len=args.seq_len)
            print("[DATA] 仅语言过滤(保留 Python)，不启用 L1-L6 质量过滤")
        else:
            if not args.data_dir:
                print("❌ online 模式需要 --data-dir")
                return 1
            data_gen, n_files = create_online_dataloader(
                data_dir=args.data_dir, tokenizer=tokenizer,
                state=state.data_position, seq_len=args.seq_len)
        state.data_position.source_type = "parquet"
        state.data_position.files_total = n_files
    elif args.mode == "offline":
        if not args.bin_data and resume_path and state.data_position.bin_path:
            args.bin_data = state.data_position.bin_path
            print(f"[INIT] 📂 从 checkpoint 恢复 bin 路径: {args.bin_data}")
        if not args.bin_data:
            print("❌ offline 模式需要 --bin-data")
            return
        # 检测数据切换: 如果 --bin-data 变了, 从新文件开头读
        prev_bin = state.data_position.bin_path if state.data_position.source_type == "bin" else ""
        is_new_bin = prev_bin and Path(args.bin_data).resolve() != Path(prev_bin).resolve()
        if is_new_bin:
            print(f"[INIT] 🔄 数据切换: {prev_bin} → {args.bin_data}, token_offset 清零")
            state.data_position.token_offset = 0
            state.round_start_tokens = start_tokens  # 新数据集的累计基线
        start_off = state.data_position.token_offset if state.data_position.source_type == "bin" else 0
        data_gen = create_offline_dataloader(
            bin_path=args.bin_data, seq_len=args.seq_len,
            start_offset=start_off, max_tokens=args.max_tokens)
        state.data_position.source_type = "bin"
        state.data_position.bin_path = args.bin_data

    # ═══════════════════ 训练循环 ═══════════════════

    # torch.compile 预热: 触发完整 forward+backward 编译
    # 用实际 batch shape 避免运行时 recompile
    if compile_enabled:
        print(f"\n[PERF] 🔥 torch.compile 预热中 (~30s)...")
        _t0 = time.time()
        dummy_x = torch.randint(0, config.vocab_size,
                                (args.batch_size, args.seq_len), device=device)
        dummy_y = torch.randint(0, config.vocab_size,
                                (args.batch_size, args.seq_len), device=device)
        torch.compiler.cudagraph_mark_step_begin()
        if amp_enabled:
            with torch.amp.autocast("cuda", dtype=dtype):
                logits = model(dummy_x)
                loss = F.cross_entropy(
                    logits.view(-1, config.vocab_size), dummy_y.view(-1),
                    ignore_index=pad_id)
                if args.grad_accum > 1:
                    loss = loss / args.grad_accum
        else:
            logits = model(dummy_x)
            loss = F.cross_entropy(
                logits.view(-1, config.vocab_size), dummy_y.view(-1),
                ignore_index=pad_id)
            if args.grad_accum > 1:
                loss = loss / args.grad_accum
        loss.backward()
        optimizer.zero_grad()
        print(f"[PERF] ✅ 预热完成 ({time.time()-_t0:.1f}s)")

    print(f"\n{'='*60}")
    print(f"🚀 开始训练")
    if args.max_tokens:
        print(f"   目标: {args.max_tokens/1e9:.1f}B tokens")
    print(f"   保存间隔: {args.save_every} step  日志间隔: {args.log_every} step")
    print(f"{'='*60}\n")

    model.train()
    step = start_step
    total_tokens = start_tokens
    step_losses = []
    t_start = time.time()

    accum_loss = 0.0
    accum_count = 0
    cycle_tokens = 0
    batch_xs, batch_ys = [], []
    best_val_loss = state.best_val_loss
    recent_loss = 0.0
    optimizer.zero_grad()

    # 首步标记
    first_step_done = False

    try:
        for x_seq, y_seq in data_gen:
            batch_xs.append(x_seq)
            batch_ys.append(y_seq)

            if len(batch_xs) < args.batch_size:
                continue

            x_batch = torch.stack(batch_xs).to(device)
            y_batch = torch.stack(batch_ys).to(device)
            batch_xs, batch_ys = [], []

            # Warmup
            if step < args.warmup_steps:
                wlr = args.lr * (step + 1) / args.warmup_steps
                for pg in optimizer.param_groups:
                    pg["lr"] = wlr

            # Forward + backward
            if compile_enabled:
                torch.compiler.cudagraph_mark_step_begin()
            if amp_enabled:
                with torch.amp.autocast("cuda", dtype=dtype):
                    logits = model(x_batch)
                    loss = F.cross_entropy(
                        logits.view(-1, config.vocab_size),
                        y_batch.view(-1), ignore_index=pad_id)
                    if args.grad_accum > 1:
                        loss = loss / args.grad_accum
            else:
                logits = model(x_batch)
                loss = F.cross_entropy(
                    logits.view(-1, config.vocab_size),
                    y_batch.view(-1), ignore_index=pad_id)
                if args.grad_accum > 1:
                    loss = loss / args.grad_accum

            loss.backward()
            accum_loss += loss.item() * (args.grad_accum if args.grad_accum > 1 else 1)
            accum_count += 1
            cycle_tokens += x_batch.shape[0] * x_batch.shape[1]

            # Optimizer step
            if accum_count >= args.grad_accum:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad()
                if step >= args.warmup_steps:
                    scheduler.step()

                step += 1
                total_tokens += cycle_tokens
                avg_loss = accum_loss / args.grad_accum
                step_losses.append(avg_loss)
                accum_loss, accum_count, cycle_tokens = 0.0, 0, 0

                if state.data_position.source_type == "bin":
                    state.data_position.token_offset = total_tokens - state.round_start_tokens

                # 第一步后打印确认
                if not first_step_done:
                    first_step_done = True
                    elapsed = time.time() - t_start
                    tok_per_sec = (total_tokens - start_tokens) / max(elapsed, 0.001)
                    print(f"[1ST] Step {step} | {total_tokens/1e6:.1f}M tok | "
                          f"Loss:{avg_loss:.4f} | LR:{optimizer.param_groups[0]['lr']:.2e} | "
                          f"{tok_per_sec:,.0f} tok/s | batch_shape={x_batch.shape}")
                    if args.max_tokens:
                        new_tokens = total_tokens - state.round_start_tokens
                        eta_h = (args.max_tokens - new_tokens) / max(tok_per_sec, 1) / 3600
                        print(f"[1ST] ETA: {eta_h:.1f}h")

                # Log
                if step % args.log_every == 0:
                    elapsed = time.time() - t_start
                    tok_per_sec = (total_tokens - start_tokens) / max(elapsed, 0.001)
                    recent_loss = np.mean(step_losses[-args.log_every:])
                    lr_now = optimizer.param_groups[0]["lr"]
                    eta = ""
                    if args.max_tokens:
                        new_tokens = total_tokens - state.round_start_tokens
                        eta_h = (args.max_tokens - new_tokens) / max(tok_per_sec, 1) / 3600
                        eta = f" ETA:{eta_h:.1f}h"
                    print(f"Step {step:6d} | {total_tokens/1e9:.2f}B tok | "
                          f"Loss:{recent_loss:.4f} | LR:{lr_now:.2e} | "
                          f"Grad:{grad_norm:.2f} | {tok_per_sec:,.0f} tok/s{eta}")

                # 停止文件（2026-09-27, watchdog 约定）：每 10 步检查一次，命中即跳出到下面的
                # final save —— 退出是干净的，文件故意保留（删掉它 = 下次启动继续训练）。
                if stop_file and step % 10 == 0 and os.path.exists(stop_file):
                    print(f"\n⏸️  检测到停止文件: {stop_file}")
                    print(f"   干净退出（已落盘的 ckpt 不受影响；删除该文件后可继续训练）")
                    break

                # Save checkpoint — two-tier strategy
                #  MILESTONE: every --save-every steps (e.g. 5000), kept forever
                #  TEMP:      every --temp-every steps (e.g. 500), deleted at next milestone
                MILESTONE_EVERY = args.save_every
                TEMP_EVERY = getattr(args, 'temp_every', 500)
                is_milestone = (step % MILESTONE_EVERY == 0)

                # ⚠️ 顺序（2026-09-22 修）：milestone 先落盘、再做验证。
                # 原来验证在保存之前 —— 一次验证崩溃就丢掉整个 milestone（真实事故：step_005000 丢失）。
                if is_milestone:
                    state.step = step
                    state.total_tokens = total_tokens
                    save_dir = ckpt_base / f"step_{step:06d}"
                    save_checkpoint(model, optimizer, scheduler, config, state, save_dir)
                    _set_latest_link(ckpt_base, save_dir.relative_to(ckpt_base).as_posix())

                    # 清理 TEMP checkpoint：只删 2 个 milestone 之前的临时检查点，
                    # 保留最后两个 5000-step 区间内的 TEMP（供 merge_checkpoints.py 融合）
                    import shutil
                    keep_from = step - 2 * MILESTONE_EVERY
                    for d in sorted(ckpt_base.iterdir()):
                        if d.is_dir() and d.name.startswith("step_"):
                            try:
                                s = int(d.name.split("_")[1])
                                # 只删 2 个 milestone 之前的 TEMP（milestone 永久保留）
                                if s < keep_from and s % MILESTONE_EVERY != 0:
                                    shutil.rmtree(d, ignore_errors=True)
                            except ValueError:
                                pass

                # Validation
                # ⚠️ 非致命（2026-09-22 修）：验证出错只警告 + 跳过本轮 val，训练继续。
                # 否则一个确定性失败会让无人值守的长跑永远卡在同一个 eval step 上反复重启崩死。
                val_loss = None
                if args.val_bin and args.eval_every and step % args.eval_every == 0:
                    try:
                        val_loss = evaluate_on_val(
                            model, args.val_bin, config, device,
                            seq_len=args.seq_len, max_batches=args.val_batches, pad_id=pad_id)
                    except Exception as _e:
                        print(f"  ⚠️  验证失败，跳过本轮 val（训练继续）: {type(_e).__name__}: {_e}")
                        val_loss = None
                    finally:
                        model.train()   # 异常时 evaluate_on_val 不会自己切回 train 模式
                    if val_loss is not None:
                        print(f"  📊 Val loss: {val_loss:.4f}")
                        if val_loss < best_val_loss:
                            best_val_loss = val_loss
                            state.best_val_loss = best_val_loss
                            best_path = ckpt_base / "best_val"
                            save_checkpoint(model, optimizer, scheduler, config, state, best_path)
                            _set_latest_link(ckpt_base, best_path.relative_to(ckpt_base).as_posix())
                            print(f"  ⭐ Best val: {val_loss:.4f}")

                if is_milestone:
                    elapsed = time.time() - t_start
                    tok_per_sec = (total_tokens - start_tokens) / max(elapsed, 0.001)
                    dp_info = (f"file#{state.data_position.file_index}"
                              if state.data_position.source_type == "parquet"
                              else f"offset={state.data_position.token_offset}")
                    save_training_log(log_path, step, total_tokens, recent_loss,
                                     lr_now, grad_norm, elapsed, tok_per_sec,
                                     val_loss=val_loss, data_pos=dp_info)

                elif step % TEMP_EVERY == 0:
                    state.step = step
                    state.total_tokens = total_tokens
                    save_dir = ckpt_base / f"step_{step:06d}"
                    save_checkpoint(model, optimizer, scheduler, config, state, save_dir)
                    # No latest_link update for TEMP saves

                # 终止 (使用本轮相对 tokens)
                if args.max_tokens and (total_tokens - state.round_start_tokens) >= args.max_tokens:
                    print(f"\n✅ 达到目标: {total_tokens/1e9:.2f}B tokens")
                    break
                if args.max_steps and step >= args.max_steps:
                    print(f"\n✅ 达到步数上限: {step}")
                    break

    except KeyboardInterrupt:
        print("\n⏸️  手动中断")

    # ── Final save ──
    state.step = step
    state.total_tokens = total_tokens
    state.best_val_loss = best_val_loss
    final_path = ckpt_base / "final"
    save_checkpoint(model, optimizer, scheduler, config, state, final_path)
    _set_latest_link(ckpt_base, final_path.relative_to(ckpt_base).as_posix())

    elapsed = time.time() - t_start
    final_loss = np.mean(step_losses[-max(1, args.log_every):]) if step_losses else 0.0
    lr_final = optimizer.param_groups[0]["lr"]
    tok_per_sec = (total_tokens - start_tokens) / max(elapsed, 0.001)
    save_training_log(log_path, step, total_tokens, final_loss, lr_final,
                     0.0, elapsed, tok_per_sec, data_pos="final")

    print(f"\n{'='*60}")
    print(f"✅ 训练完成!")
    print(f"   Steps: {step}  Tokens: {total_tokens/1e9:.2f}B  "
          f"Time: {elapsed/3600:.1f}h  Speed: {tok_per_sec:,.0f} tok/s")
    if best_val_loss < float("inf"):
        print(f"   Best val: {best_val_loss:.4f}")
    print(f"   Checkpoint: {final_path}")
    print(f"{'='*60}")


# ═══════════════════ CLI ═══════════════════

def main():
    parser = argparse.ArgumentParser(description="CodeLM-1B (1095.9M) 预训练 — 1B WSM 项目（默认值即本项目配置）")

    g_mode = parser.add_argument_group("模式")
    g_mode.add_argument("--mode", choices=["online", "offline"], default="offline")
    g_mode.add_argument("--data-dir", type=str, default=None)
    g_mode.add_argument("--nofilter-lang-only", action="store_true",
                        help="仅语言过滤(保留 .py) + 流式在线训练, 不含 L1-L6; --data-dir 可逗号分隔多目录 (nofilter 公平基线)")
    g_mode.add_argument("--bin-data", type=str, default="data/all/train.bin",
                        help="本项目默认：31.01B tokens 的 uint16 训练流")
    g_mode.add_argument("--val-bin", type=str, default="data/all/val.bin")

    g_resume = parser.add_argument_group("恢复 & Optimizer")
    g_resume.add_argument("--resume", type=str, default=None)
    g_resume.add_argument("--auto-resume", action="store_true")
    g_resume.add_argument("--reset-optimizer", action="store_true")
    g_resume.add_argument("--lr-override", type=float, default=None)
    g_resume.add_argument("--ckpt-dir", type=str, default="checkpoints_wsm_1b")
    g_resume.add_argument("--log-dir", type=str, default="logs_1b")
    g_resume.add_argument("--stop-file", type=str,
                          default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "STOP_TRAINING"),
                          help="该文件存在时训练每 10 步检查一次并干净退出（默认 = 脚本同目录的 STOP_TRAINING）")

    g_train = parser.add_argument_group("训练超参数")
    g_train.add_argument("--lr", type=float, default=2.5e-4)
    g_train.add_argument("--batch-size", type=int, default=6)
    g_train.add_argument("--grad-accum", type=int, default=8)   # 6x8x1024 = 49,152 tok/step（与 435M-v2 主跑程同预算）
    g_train.add_argument("--max-tokens", type=int, default=31013881856,
                         help="本轮（当前数据集）token 上限，用于终止条件；默认 = 本项目 31.01B 预算")
    g_train.add_argument("--total-tokens", type=int, default=None,
                         help="全局总 tokens（三数据集总和），用于 LR 调度（衰减/cooldown）区间计算，跨轮必须一致")
    g_train.add_argument("--max-steps", type=int, default=None)
    g_train.add_argument("--warmup-steps", type=int, default=500)
    g_train.add_argument("--t-max", type=int, default=50000,
                         help="cosine: cycle length; wsd: total training steps")
    g_train.add_argument("--eta-min-factor", type=float, default=0.1)
    g_train.add_argument("--lr-schedule", choices=["cosine", "wsd"], default="wsd",
                         help="LR schedule: cosine annealing or warmup-stable-decay")
    g_train.add_argument("--wsd-decay-fraction", type=float, default=0.0,
                         help="WSM: 0.0 = 无衰减 (warmup+stable), 融合靠 merge_checkpoints.py")
    g_train.add_argument("--lr-decay-start-frac", type=float, default=0.10,
                         help="本项目配方：从倒数这个比例处开始线性降 LR（0.10 = 最后 10%% 起）；0 = 关闭")
    g_train.add_argument("--lr-decay-hold-frac", type=float, default=0.05,
                         help="线性降到 --final-lr 的位置（0.05 = 剩最后 5%% 时降到位），之后保持到结束")
    g_train.add_argument("--final-lr-steps", type=int, default=0,
                         help="最后 N 步用 --final-lr 的 cooldown (0=关闭)。仅最后一个数据集轮次传入")
    g_train.add_argument("--final-lr", type=float, default=1e-4,
                         help="cooldown 阶段学习率 (配合 --final-lr-steps)")
    g_train.add_argument("--compile-mode", choices=["reduce-overhead", "default", "none"],
                         default="default",
                         help="torch.compile 模式: default(无CUDA graphs,稳;本项目默认) / reduce-overhead(CUDA graphs,最快,"
                              "但会与本项目的 fp8 训练步冲突: 'accessing tensor output of CUDAGraphs that has been overwritten') / none(不编译,eager)")
    g_train.add_argument("--weight-decay", type=float, default=0.1)
    g_train.add_argument("--grad-clip", type=float, default=1.0)
    g_train.add_argument("--beta1", type=float, default=0.9)
    g_train.add_argument("--beta2", type=float, default=0.95)
    g_train.add_argument("--dropout", type=float, default=0.0)

    g_arch = parser.add_argument_group("模型架构")
    g_arch.add_argument("--d_model", type=int, default=2048)
    g_arch.add_argument("--num-layers", type=int, default=20)
    g_arch.add_argument("--num-heads", type=int, default=16)
    g_arch.add_argument("--d_ff", type=int, default=5120)   # 1095.9M 参数（1B 配方）
    g_arch.add_argument("--seq-len", type=int, default=1024)

    g_prec = parser.add_argument_group("精度")
    g_prec.add_argument("--fp8", action=argparse.BooleanOptionalAction, default=True,
                        help="线性层走 fp8 (torch._scaled_mm, per-tensor 动态缩放); 权重/优化器状态仍为 fp32。"
                             "本项目默认开启（A/B 实测 1.31x、末点 loss gap +0.0073 nats）；用 --no-fp8 关闭")

    g_log = parser.add_argument_group("日志 & 保存")
    g_log.add_argument("--log-every", type=int, default=10)
    g_log.add_argument("--save-every", type=int, default=5000)
    g_log.add_argument("--temp-every", type=int, default=500)
    g_log.add_argument("--eval-every", type=int, default=5000)
    g_log.add_argument("--val-batches", type=int, default=250)
    g_log.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    # 验证
    if args.mode == "online" and not args.data_dir:
        print("❌ online 模式需要 --data-dir")
        return 1
    if args.mode == "offline" and not args.bin_data and not args.auto_resume and not args.resume:
        print("❌ offline 模式需要 --bin-data (首次训练)")
        return 1

    if args.lr_override and args.reset_optimizer:
        print("⚠️  --lr-override + --reset-optimizer: optimizer 已重建, lr-override 仍应用")

    # 打印非默认参数
    defaults = {a.dest: a.default for a in parser._actions if a.dest != 'help'}
    overrides = {k: getattr(args, k) for k in defaults if getattr(args, k) != defaults.get(k)}
    if overrides:
        print(f"[ARGS] 非默认参数: {overrides}")

    run_training(args)
    return 0


if __name__ == "__main__":
    exit(main())
