"""Geometry-Aware Cross-Modal Attention (GeoCA) for RGB-depth fusion."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_coord_grid(h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy], dim=-1).view(h * w, 2)  # [N,2]


class _SobelGrad(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        gx = F.conv2d(z, self.kx.to(dtype=z.dtype), padding=1)
        gy = F.conv2d(z, self.ky.to(dtype=z.dtype), padding=1)
        g = torch.sqrt(gx * gx + gy * gy + 1e-6)
        return torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)


class GeometryAdaptiveLocalMixer(nn.Module):
    def __init__(self, c_in: int, c_hidden: int, ksize: int = 3) -> None:
        super().__init__()
        pad1, pad2, pad3 = 1, 2, 3
        self.pre = nn.Sequential(
            nn.Conv2d(c_in, c_hidden, kernel_size=1, bias=False),
            nn.GroupNorm(32, c_hidden),
            nn.GELU(),
        )
        self.dw1 = nn.Conv2d(c_hidden, c_hidden, kernel_size=ksize, padding=pad1, dilation=1, groups=c_hidden, bias=False)
        self.dw2 = nn.Conv2d(c_hidden, c_hidden, kernel_size=ksize, padding=pad2, dilation=2, groups=c_hidden, bias=False)
        self.dw3 = nn.Conv2d(c_hidden, c_hidden, kernel_size=ksize, padding=pad3, dilation=3, groups=c_hidden, bias=False)
        self.pw = nn.Conv2d(c_hidden, c_hidden, kernel_size=1, bias=False)
        self.sobel = _SobelGrad()
        self.weight_net = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(16, 3, kernel_size=1),
        )

    @torch.cuda.amp.custom_fwd(cast_inputs=torch.float32)
    def forward(self, x: torch.Tensor, z: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        z = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        if valid_mask is None:
            valid_mask = (z > 0).to(z.dtype)
        else:
            valid_mask = torch.nan_to_num(valid_mask.to(dtype=z.dtype, device=z.device), nan=0.0, posinf=0.0, neginf=0.0)

        grad = self.sobel(z)
        w_logits = self.weight_net(torch.cat([z, grad], dim=1))
        w = torch.softmax(w_logits.float(), dim=1).to(dtype=x.dtype)

        h = self.pre(x)
        y1 = self.dw1(h)
        y2 = self.dw2(h)
        y3 = self.dw3(h)
        y = w[:, 0:1] * y1 + w[:, 1:2] * y2 + w[:, 2:3] * y3
        y = self.pw(y)
        y = torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        return y * valid_mask + h * (1.0 - valid_mask)


@dataclass
class GeoRoutingConfig:
    num_heads: int = 8
    patch_size: int = 1
    route_grid: int = 6
    topk: int = 32
    attn_dropout: float = 0.0
    proj_dropout: float = 0.0
    lambda_d_init: float = 1.0
    lambda_s_init: float = 1.0
    alpha_init: float = 1.0
    coeff_max: float = 10.0  # clamp upper bound to avoid exploding geometry bias


class GeoRoutedCrossAttention(nn.Module):
    def __init__(self, channels: int, cfg: GeoRoutingConfig) -> None:
        super().__init__()
        if channels % cfg.num_heads != 0:
            raise ValueError(f"channels={channels} must be divisible by num_heads={cfg.num_heads}")
        self.channels = int(channels)
        self.cfg = cfg
        self.patch_size = int(max(1, cfg.patch_size))
        self.route_grid = int(max(1, cfg.route_grid))
        self.topk = int(max(1, cfg.topk))
        self.num_heads = int(cfg.num_heads)
        self.head_dim = self.channels // self.num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(self.channels, self.channels, bias=False)
        self.k_proj = nn.Linear(self.channels, self.channels, bias=False)
        self.v_proj = nn.Linear(self.channels, self.channels, bias=False)
        self.out_proj = nn.Linear(self.channels, self.channels, bias=False)
        self.proj_drop = nn.Dropout(cfg.proj_dropout)
        self.attn_drop = nn.Dropout(cfg.attn_dropout)

        self.lambda_d_param = nn.Parameter(torch.tensor(float(cfg.lambda_d_init)))
        self.lambda_s_param = nn.Parameter(torch.tensor(float(cfg.lambda_s_init)))
        self.alpha_param = nn.Parameter(torch.tensor(float(cfg.alpha_init)))
        self.coeff_max = float(max(1e-3, cfg.coeff_max))

        # Cache for deterministic grid assignment (populated lazily)
        self._cid_cache: dict = {}

    def _patchify(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        p = self.patch_size
        if p > 1:
            x = F.avg_pool2d(x, kernel_size=p, stride=p)
        hp, wp = x.shape[-2:]
        tok = x.flatten(2).transpose(1, 2)  # [B,N,C]
        return tok, hp, wp

    def _unpatchify(self, tok: torch.Tensor, hp: int, wp: int, h: int, w: int) -> torch.Tensor:
        b, n, c = tok.shape
        x = tok.transpose(1, 2).contiguous().view(b, c, hp, wp)
        if (hp, wp) != (h, w):
            x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        return x

    def _coarse_assign(self, hp: int, wp: int, device: torch.device) -> torch.Tensor:
        key = (hp, wp, device)
        if key not in self._cid_cache:
            g = self.route_grid
            ys = torch.arange(hp, device=device)
            xs = torch.arange(wp, device=device)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            gy = torch.clamp((yy.float() / max(hp, 1) * g).long(), min=0, max=g - 1)
            gx = torch.clamp((xx.float() / max(wp, 1) * g).long(), min=0, max=g - 1)
            self._cid_cache[key] = (gy * g + gx).view(-1)  # [N]
        return self._cid_cache[key]

    @torch.cuda.amp.custom_fwd(cast_inputs=torch.float32)
    def forward(
        self,
        q_feat: torch.Tensor,
        kv_feat: torch.Tensor,
        z: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, c, h, w = q_feat.shape
        z = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        if valid_mask is None:
            valid_mask = (z > 0).to(z.dtype)
        else:
            valid_mask = torch.nan_to_num(valid_mask.to(dtype=z.dtype, device=z.device), nan=0.0, posinf=0.0, neginf=0.0)

        q_tok, hp, wp = self._patchify(q_feat)
        kv_tok, _, _ = self._patchify(kv_feat)
        z_tok, _, _ = self._patchify(z)
        v_tok, _, _ = self._patchify(valid_mask)

        n = q_tok.size(1)
        z_flat = z_tok.squeeze(-1)  # [B,N]
        v_flat = v_tok.squeeze(-1)  # [B,N]
        coords = _make_coord_grid(hp, wp, q_tok.device, q_tok.dtype)  # [N,2]

        q = self.q_proj(q_tok).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)  # [B,h,N,d]
        k = self.k_proj(kv_tok).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_tok).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

        ld = F.softplus(self.lambda_d_param).clamp_max(self.coeff_max)
        ls = F.softplus(self.lambda_s_param).clamp_max(self.coeff_max)
        alpha = F.softplus(self.alpha_param).clamp_max(self.coeff_max)

        cid = self._coarse_assign(hp, wp, q_feat.device)  # [N]
        nc = self.route_grid * self.route_grid

        coarse_q = torch.zeros((b, nc, self.num_heads, self.head_dim), device=q_feat.device, dtype=q.dtype)
        coarse_z = torch.zeros((b, nc), device=q_feat.device, dtype=q.dtype)
        coarse_xy = torch.zeros((nc, 2), device=q_feat.device, dtype=q.dtype)

        for cidx in range(nc):
            idx = torch.nonzero(cid == cidx, as_tuple=False).view(-1)
            if idx.numel() == 0:
                continue
            coarse_q[:, cidx] = q[:, :, idx, :].mean(dim=2)  # [B,h,d]
            coarse_z[:, cidx] = z_flat[:, idx].mean(dim=1)
            coarse_xy[cidx] = coords[idx].mean(dim=0)

        coarse_q = coarse_q.permute(0, 2, 1, 3)  # [B,h,Nc,d]
        coarse_content = torch.einsum("bhcd,bhnd->bhcn", coarse_q, k) * self.scale
        coarse_content = torch.nan_to_num(coarse_content, nan=0.0, posinf=1e4, neginf=-1e4)
        coarse_attn = F.softmax(coarse_content, dim=-1)

        # Multiplicative geometry prior decay for routing
        coarse_dz = (coarse_z.unsqueeze(-1) - z_flat.unsqueeze(1)).abs()  # [B,Nc,N]
        coarse_dxy = (coarse_xy.unsqueeze(1) - coords.unsqueeze(0)).abs().sum(dim=-1).unsqueeze(0)  # [1,Nc,N]
        coarse_geom = (alpha * (ld * coarse_dz + ls * coarse_dxy)).clamp(0.0, 50.0)
        coarse_geo_decay = torch.exp(-coarse_geom).unsqueeze(1)  # [B,1,Nc,N]
        coarse_attn = coarse_attn * coarse_geo_decay

        coarse_key_valid = (v_flat > 0).unsqueeze(1).unsqueeze(1)  # [B,1,1,N]
        coarse_attn = coarse_attn.masked_fill(~coarse_key_valid, 0.0)
        coarse_attn = coarse_attn / coarse_attn.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        k_top = min(self.topk, n)
        topk_idx = torch.topk(coarse_attn.mean(dim=1), k=k_top, dim=-1).indices  # [B,Nc,k]

        # ── Fine attention (per-cell loop) ──
        out_heads = torch.zeros((b, self.num_heads, n, self.head_dim), device=q.device, dtype=torch.float32)

        for cidx in range(nc):
            idx_q = torch.nonzero(cid == cidx, as_tuple=False).view(-1)  # [nq]
            if idx_q.numel() == 0:
                continue

            q_c = q[:, :, idx_q, :].float()   # [B,h,nq,d]
            z_qc = z_flat[:, idx_q].float()    # [B,nq]
            v_qc = v_flat[:, idx_q].float()    # [B,nq]
            xy_qc = coords[idx_q].float()      # [nq,2]

            idx_k = topk_idx[:, cidx, :]  # [B,k]
            idx_k_ex = idx_k[:, None, :, None].expand(b, self.num_heads, k_top, self.head_dim)
            k_c = torch.gather(k, dim=2, index=idx_k_ex).float()   # [B,h,k,d]
            v_c = torch.gather(v, dim=2, index=idx_k_ex).float()   # [B,h,k,d]

            z_kc = z_flat.gather(1, idx_k).float()   # [B,k]
            v_kc = v_flat.gather(1, idx_k).float()   # [B,k]
            xy_kc = coords[idx_k].float()             # [B,k,2]

            content_logits = torch.einsum("bhnd,bhkd->bhnk", q_c, k_c) * self.scale  # [B,h,nq,k]
            content_logits = torch.nan_to_num(content_logits, nan=0.0, posinf=1e4, neginf=-1e4)
            attn = F.softmax(content_logits, dim=-1)

            # Multiplicative geometry prior decay
            dz = (z_qc[:, :, None] - z_kc[:, None, :]).abs()   # [B,nq,k]
            dxy = (xy_qc[None, :, None, :] - xy_kc[:, None, :, :]).abs().sum(-1)  # [B,nq,k]
            geom = (alpha * (ld * dz + ls * dxy)).clamp(0.0, 50.0)
            geo_decay = torch.exp(-geom)  # [B,nq,k]

            valid_pair = (v_qc[:, :, None] > 0) & (v_kc[:, None, :] > 0)  # [B,nq,k]
            attn = attn * geo_decay.unsqueeze(1)
            attn = attn.masked_fill(~valid_pair.unsqueeze(1), 0.0)
            attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            attn = self.attn_drop(attn)

            o_c = torch.einsum("bhnk,bhkd->bhnd", attn, v_c).to(dtype=out_heads.dtype)  # [B,h,nq,d]
            out_heads[:, :, idx_q, :] = o_c

        out = out_heads.transpose(1, 2).contiguous().view(b, n, c)  # [B,N,C]

        query_invalid = (v_flat <= 0).unsqueeze(-1)  # [B,N,1]
        out = out.masked_fill(query_invalid, 0.0)
        out = torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

        out = self.proj_drop(self.out_proj(out))
        delta = self._unpatchify(out, hp, wp, h, w)
        return delta


class GeoRCABlock(nn.Module):
    def __init__(self, channels: int, cfg: GeoRoutingConfig) -> None:
        super().__init__()
        self.channels = int(channels)
        self.grca_rd = GeoRoutedCrossAttention(channels=channels, cfg=cfg)
        self.grca_dr = GeoRoutedCrossAttention(channels=channels, cfg=cfg)
        self.galm = GeometryAdaptiveLocalMixer(c_in=2 * channels, c_hidden=channels)
        self.out = nn.Conv2d(2 * channels, 2 * channels, kernel_size=1, bias=False)
        self.out_bn = nn.GroupNorm(32, 2 * channels)

    @torch.cuda.amp.custom_fwd(cast_inputs=torch.float32)
    def forward(
        self,
        r: torch.Tensor,
        d: torch.Tensor,
        z: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        delta_r = self.grca_rd(q_feat=r, kv_feat=d, z=z, valid_mask=valid_mask)
        delta_d = self.grca_dr(q_feat=d, kv_feat=r, z=z, valid_mask=valid_mask)
        local = self.galm(torch.cat([r, d], dim=1), z=z, valid_mask=valid_mask)

        # ── diagnostics (detached, no grad) ──
        with torch.no_grad():
            if valid_mask is not None:
                self._last_valid_ratio = float(valid_mask.mean())
            else:
                self._last_valid_ratio = float((z > 0).float().mean())
            self._last_local_mean = float(local.abs().mean())

        r_hat = r + delta_r + local
        d_hat = d + delta_d
        y = torch.cat([r_hat, d_hat], dim=1)  # [B,2C,H,W]
        y = self.out_bn(self.out(y))
        return torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)


class _DinoSpatialAdapter(nn.Module):
    def __init__(self, c3: int, c4: int) -> None:
        super().__init__()
        self.conv3 = nn.Conv2d(768, c3, kernel_size=1, bias=False)
        self.conv4 = nn.Conv2d(768, c4, kernel_size=1, bias=False)

    def forward(self, dino: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, c = dino.shape
        if t <= 1:
            raise ValueError(f"Unexpected DINO token count: t={t}")

        patch = dino[:, 1:, :]  # drop cls
        tp = patch.shape[1]
        s = int(math.sqrt(tp))
        if s * s != tp:
            raise ValueError(f"DINO patch token count is not a perfect square: Tp={tp}")

        fmap = patch.transpose(1, 2).contiguous().view(b, c, s, s)  # [B,768,S,S]
        d3 = F.interpolate(fmap, size=(24, 24), mode="bilinear", align_corners=False)
        d4 = F.interpolate(fmap, size=(12, 12), mode="bilinear", align_corners=False)
        return self.conv3(d3), self.conv4(d4)


class GeoRCA_FusionNet(nn.Module):
    def __init__(
        self,
        *,
        rgb_channels: Sequence[int] = (128, 256, 512, 1024),
        depth_channels: Sequence[int] = (96, 192, 384, 768),
        patch_sizes: Sequence[int] = (4, 2, 1, 1),
        route_grids: Sequence[int] = (6, 6, 6, 6),
        topk: Sequence[int] = (48, 48, 64, 64),
        num_heads: Sequence[int] = (4, 8, 8, 8),
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
        depth_min: Optional[float] = None,
        depth_max: Optional[float] = None,
        depth_scale: Optional[float] = 1000.0,  # mm->m by default for stability
        coeff_max: float = 10.0,
    ) -> None:
        super().__init__()
        if not (len(rgb_channels) == len(depth_channels) == 4):
            raise ValueError("GeoRCA_FusionNet expects 4 scales for rgb_channels/depth_channels.")

        self.depth_min = depth_min
        self.depth_max = depth_max
        self.depth_scale = depth_scale

        c1, c2, c3, c4 = [int(x) for x in depth_channels]
        self.rgb_proj = nn.ModuleList(
            [nn.Conv2d(int(rgb_channels[i]), int(depth_channels[i]), kernel_size=1, bias=False) for i in range(4)]
        )

        self.clip3 = nn.Conv2d(1024, c3, kernel_size=1, bias=False)
        self.clip4 = nn.Conv2d(2048, c4, kernel_size=1, bias=False)
        self.dino_adapt = _DinoSpatialAdapter(c3=c3, c4=c4)
        # Keep residual-add injection style, but project semantics to full 2C
        # instead of duplicating the same C-map to both halves.
        self.sem3_proj = nn.Conv2d(c3, 2 * c3, kernel_size=1, bias=False)
        self.sem4_proj = nn.Conv2d(c4, 2 * c4, kernel_size=1, bias=False)

        self.blocks = nn.ModuleList()
        for i, c in enumerate(depth_channels):
            cfg = GeoRoutingConfig(
                num_heads=int(num_heads[i]),
                patch_size=int(patch_sizes[i]),
                route_grid=int(route_grids[i]),
                topk=int(topk[i]),
                attn_dropout=attn_dropout,
                proj_dropout=proj_dropout,
                coeff_max=coeff_max,
            )
            self.blocks.append(GeoRCABlock(channels=int(c), cfg=cfg))

    def _preprocess_depth(self, z: torch.Tensor) -> torch.Tensor:
        z = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        if self.depth_min is not None or self.depth_max is not None:
            z = z.clamp(
                min=self.depth_min if self.depth_min is not None else -torch.inf,
                max=self.depth_max if self.depth_max is not None else torch.inf,
            )
        if self.depth_scale is not None and float(self.depth_scale) != 0.0:
            z = z / float(self.depth_scale)
        return torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)

    def forward(
        self,
        rgb: Sequence[torch.Tensor],
        depth: Sequence[torch.Tensor],
        clip: Sequence[torch.Tensor],
        dino_feature: torch.Tensor,
        depth_raw: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(rgb) != 4 or len(depth) != 4:
            raise ValueError(f"Expected 4 RGB/Depth scales, got len(rgb)={len(rgb)}, len(depth)={len(depth)}.")
        if len(clip) < 4:
            raise ValueError(f"Expected CLIP feature list with >=4 scales, got {len(clip)}.")
        if depth_raw is None:
            raise ValueError("GeoRCA_FusionNet requires raw depth maps via depth_raw.")

        r = [self.rgb_proj[i](rgb[i]) for i in range(4)]
        d = [depth[i] for i in range(4)]

        outs = []
        for i in range(4):
            _, _, h, w = d[i].shape
            z = F.interpolate(depth_raw, size=(h, w), mode="nearest")
            z = z.to(dtype=d[i].dtype, device=d[i].device)
            z = self._preprocess_depth(z)
            valid = (z > 0).to(z.dtype)
            y = self.blocks[i](r=r[i], d=d[i], z=z, valid_mask=valid)
            outs.append(torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0))

        clip3 = self.clip3(clip[2])   # [B,C3,24,24]
        clip4 = self.clip4(clip[3])   # [B,C4,12,12]
        dino3, dino4 = self.dino_adapt(dino_feature)  # [B,C3,24,24], [B,C4,12,12]
        sem3 = torch.nan_to_num(clip3 + dino3, nan=0.0, posinf=0.0, neginf=0.0)
        sem4 = torch.nan_to_num(clip4 + dino4, nan=0.0, posinf=0.0, neginf=0.0)

        sem3_2c = self.sem3_proj(sem3)  # [B,2*C3,H,W]
        sem4_2c = self.sem4_proj(sem4)  # [B,2*C4,H,W]
        outs[2] = torch.nan_to_num(outs[2] + sem3_2c, nan=0.0, posinf=0.0, neginf=0.0)
        outs[3] = torch.nan_to_num(outs[3] + sem4_2c, nan=0.0, posinf=0.0, neginf=0.0)

        return outs[0], outs[1], outs[2], outs[3]

    @torch.no_grad()
    def get_diagnostics(self) -> dict:
        """Return per-block valid depth ratios from the last forward pass."""
        diag = {}
        for i, blk in enumerate(self.blocks):
            vr = getattr(blk, '_last_valid_ratio', None)
            lm = getattr(blk, '_last_local_mean', None)
            diag[f'block{i}_valid_ratio'] = vr
            diag[f'block{i}_local_mean'] = lm
        vrs = [v for v in [getattr(b, '_last_valid_ratio', None) for b in self.blocks] if v is not None]
        lms = [v for v in [getattr(b, '_last_local_mean', None) for b in self.blocks] if v is not None]
        diag['avg_valid_ratio'] = sum(vrs) / len(vrs) if vrs else None
        diag['avg_local_mean'] = sum(lms) / len(lms) if lms else None
        return diag
