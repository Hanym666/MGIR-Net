# Copyright (c) [2012]-[2026] Shanghai Yitu Technology Co., Ltd.
#
# This source code is licensed under the Clear BSD License
# LICENSE file in the root directory of this file
# All rights reserved.
"""Train MGIR-Net on RGB, depth, and ingredient text."""

import argparse

from utils.training_log import add_logging_arguments, format_epoch_summary

parser = argparse.ArgumentParser(description="Train MGIR-Net for food nutrition estimation")
parser.add_argument('--dataset', choices=["nutrition_rgbd"], default='nutrition_rgbd')
parser.add_argument('--b', type=int, default=2, help='batch size')
parser.add_argument('--log', '-log', type=str, default='./logs', help='root directory for experiment outputs')
parser.add_argument('--exp_name', type=str, default=None, help='experiment name (default: timestamp)')
parser.add_argument('--epochs', type=int, default=150, help='number of training epochs')
parser.add_argument('--data_root', required=True, help='Nutrition5k root containing imagery/')
parser.add_argument('--pretrained_root', required=True, help='directory containing Swin, ConvNeXt, CLIP, and DINOv2 weights')
parser.add_argument('--dish_ingredients_csv', type=str, default='dish_ingredients.csv', help='dish-ingredients mapping csv path')
parser.add_argument('--num_workers', type=int, default=32, help='dataloader worker count')
parser.add_argument('--grad_clip', type=float, default=5.0, help='global grad norm clip (<=0 disables)')
parser.add_argument('--lr_backbone', type=float, default=1e-5, help='lr for Swin/ConvNeXt')
parser.add_argument('--lr_mm_fusion', type=float, default=5e-5, help='lr for MM fusion net_cat')
parser.add_argument('--lr_text', type=float, default=2e-5, help='lr for text_encoder/text_ca')
parser.add_argument('--lr_head', type=float, default=5e-5, help='lr for regression heads')
parser.add_argument('--text_encoder_type', choices=['77', 'prompt'], default='77', help='text encoder type: 77 token encoder or prompt encoder')
parser.add_argument('--prompt_n_ctx', type=int, default=8, help='number of learnable context tokens for prompt encoder')
add_logging_arguments(parser)
parser.add_argument('--freeze_backbone', action='store_true', help='freeze Swin and ConvNeXt during training')
parser.add_argument('--lambda_p', type=float, default=0.2, help='weight for PMAE term in uncertainty loss')
parser.add_argument('--log_var_min', type=float, default=-4.0, help='lower clamp for predicted log-variance')
parser.add_argument('--log_var_max', type=float, default=2.0, help='upper clamp for predicted log-variance')
parser.add_argument('--reliability_tau', type=float, default=1.0, help='softmax temperature for reliability-weighted pooling')
parser.add_argument('--reliability_hidden_dim', type=int, default=512, help='hidden dim for ingredient reliability scorer')
parser.add_argument('--reliability_dropout', type=float, default=0.1, help='dropout for ingredient reliability scorer')
parser.add_argument('--reasoning_slot_dim', type=int, default=512, help='slot dim for visible/hidden reasoning branch')
parser.add_argument('--num_visible_slots', type=int, default=8, help='number of visible slots')
parser.add_argument('--num_hidden_slots', type=int, default=4, help='number of hidden slots')
parser.add_argument('--reasoning_num_heads', type=int, default=8, help='number of heads in visible slot attention')
parser.add_argument('--reasoning_hidden_dim', type=int, default=512, help='hidden dim in reasoning branch MLPs')
parser.add_argument('--reasoning_dropout', type=float, default=0.1, help='dropout in visible/hidden reasoning branch')
parser.add_argument('--lambda_slot_div', type=float, default=1e-3, help='weight of intra-group slot diversity regularization')
parser.add_argument('--lambda_slot_inter', type=float, default=1e-3, help='weight of visible-hidden slot separation regularization')
parser.add_argument('--lambda_delta_reg', type=float, default=1e-4, help='weight of residual correction L2 regularization')
parser.add_argument('--depth_subdir', type=str, default='realsense_overhead', help='folder under imagery that contains dish_xxx/depth_raw.png')
parser.add_argument('--depth_raw_name', type=str, default='depth_raw.png', help='depth raw filename')
parser.add_argument('--depth_clip_min', type=float, default=100.0, help='clip positive depth values below this threshold')
parser.add_argument('--depth_clip_max', type=float, default=4000.0, help='clip depth values above this threshold')
parser.add_argument('--georca_depth_scale', type=float, default=1000.0, help='GeoRCA depth scale (e.g. 1000 for mm->m)')
parser.add_argument('--georca_coeff_max', type=float, default=10.0, help='GeoRCA max clamp for geometry coefficients')
args = parser.parse_args()

# Keep command-line help available before training dependencies are installed.
import inspect
import json
import os
from collections import OrderedDict
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from model.clip_resnet import clipresnet101
from model.convnext import convnext_small
from model.dino_feature import DINOFeatureExtractor
from model.georca_fusion import GeoRCA_FusionNet
from model.nutrition_text_prompt import OpenCLIPIngredient77Encoder, OpenCLIPIngredientPromptEncoder
from model.swin_transformer import SwinTransformer
from modules.fusion import NutritionRegressionHead
from modules.reliability_text_img_ca import IngredientReliabilityMLP
from modules.reliability_text_img_ca_progressive import FourScaleProgressiveReliabilityTextCA
from modules.visible_hidden_reasoning_token_evidence import VisibleHiddenCorrectionBranch
from text.nutrition_rgbd_text_dataset import NutritionRGBDText

device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
best_loss = 10000

def _make_experiment_dir(log_root: str, exp_name: str | None) -> str:
    if exp_name is None or str(exp_name).strip() == "":
        exp_name = datetime.now().strftime("exp_%Y%m%d_%H%M%S")
    exp_dir = os.path.join(log_root, exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    return exp_dir

exp_dir = _make_experiment_dir(args.log, args.exp_name)
log_file_path = os.path.join(exp_dir, "train_log.txt")

def log(msg: str):
    try:
        with open(log_file_path, "a", encoding="utf-8") as f:
            f.write(str(msg) + "\n")
            f.flush()
    except Exception:
        pass
    try:
        tqdm.write(str(msg))
    except Exception:
        print(msg)

log("=" * 60)
log("MGIR-Net training")
log(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
log(f"Experiment Dir: {exp_dir}")
log(f"Device: {device}")
log("=" * 60)

try:
    with open(os.path.join(exp_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)
except Exception as e:
    log(f"[WARN] Failed to write config.json: {e}")

log("==> Preparing data..")

# Data loading
def _resolve_path(p: str) -> str:
    if os.path.isabs(p):
        return p
    cands = [
        os.path.join(args.data_root, p),
        os.path.join(os.getcwd(), p),
    ]
    for x in cands:
        if os.path.exists(x):
            return x
    return cands[0]

def _build_text_dataloaders():
    train_transform = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    test_transform = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    imagery_root = os.path.join(args.data_root, "imagery")
    rgb_train = os.path.join(imagery_root, "rgb_in_overhead_train_processed.txt")
    rgbd_train = os.path.join(imagery_root, "rgbd_train_processed.txt")
    rgb_test = os.path.join(imagery_root, "rgb_in_overhead_test_processed1.txt")
    rgbd_test = os.path.join(imagery_root, "rgbd_test_processed1.txt")
    dish_csv = _resolve_path(args.dish_ingredients_csv)

    trainset = NutritionRGBDText(
        imagery_root=imagery_root,
        rgb_txt_file=rgb_train,
        rgbd_txt_file=rgbd_train,
        dish_ingredients_csv=dish_csv,
        transform=train_transform,
        depth_subdir=args.depth_subdir,
        depth_raw_name=args.depth_raw_name,
        depth_clip_min=args.depth_clip_min,
        depth_clip_max=args.depth_clip_max,
        depth_out_h=384,
        depth_out_w=384,
    )
    testset = NutritionRGBDText(
        imagery_root=imagery_root,
        rgb_txt_file=rgb_test,
        rgbd_txt_file=rgbd_test,
        dish_ingredients_csv=dish_csv,
        transform=test_transform,
        depth_subdir=args.depth_subdir,
        depth_raw_name=args.depth_raw_name,
        depth_clip_min=args.depth_clip_min,
        depth_clip_max=args.depth_clip_max,
        depth_out_h=384,
        depth_out_w=384,
    )
    train_loader = DataLoader(
        trainset,
        batch_size=args.b,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        testset,
        batch_size=args.b,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader


def _build_georca_fusion():
    sig = inspect.signature(GeoRCA_FusionNet.__init__)
    kwargs = {}
    if 'depth_scale' in sig.parameters:
        kwargs['depth_scale'] = float(args.georca_depth_scale)
    if 'coeff_max' in sig.parameters:
        kwargs['coeff_max'] = float(args.georca_coeff_max)
    return GeoRCA_FusionNet(**kwargs), kwargs

# Model setup
backbone = SwinTransformer()
backbone2 = convnext_small(pretrained=False, in_22k=False)
net_cat, georca_kwargs = _build_georca_fusion()
net_dino = DINOFeatureExtractor(os.path.join(args.pretrained_root, "DINOv2-base"))
image_clip = clipresnet101(os.path.join(args.pretrained_root, "clip_resnet101.pth"))

def _build_text_encoder(enc_type: str, prompt_n_ctx: int):
    base_77 = OpenCLIPIngredient77Encoder()
    if enc_type == '77':
        return base_77, False
    if enc_type == 'prompt':
        prompt_enc = OpenCLIPIngredientPromptEncoder.from_open_clip(
            base_77.clip_model,
            tokenizer=base_77._tokenizer,
            n_ctx=prompt_n_ctx,
            attr_dim=4,
        )
        # Keep CLIP text tower frozen, train prompt/context parameters only.
        prompt_enc.freeze_base()
        return prompt_enc, True
    raise ValueError(f"Unsupported text encoder type: {enc_type}")

text_encoder, text_encoder_trainable = _build_text_encoder(args.text_encoder_type, args.prompt_n_ctx)
log(f"[CONFIG] text_encoder_type={args.text_encoder_type} | text_encoder_trainable={'ON' if text_encoder_trainable else 'OFF'}")

# Progressive cross-attention over four visual scales.
text_ca = FourScaleProgressiveReliabilityTextCA(
    text_dim=512,
    c1=192,
    c2=384,
    c3=768,
    c4=1536,
    reliability_tau=args.reliability_tau,
)
reliability_scorer = IngredientReliabilityMLP(
    in_dim=512,
    visual_dim=1536,
    hidden_dim=args.reliability_hidden_dim,
    dropout=args.reliability_dropout,
)
reasoning_branch = VisibleHiddenCorrectionBranch(
    text_dim=512,
    img_dim=1536,
    slot_dim=args.reasoning_slot_dim,
    num_visible_slots=args.num_visible_slots,
    num_hidden_slots=args.num_hidden_slots,
    num_heads=args.reasoning_num_heads,
    hidden_dim=args.reasoning_hidden_dim,
    dropout=args.reasoning_dropout,
)

class ParallelGaussianHead(nn.Module):
    """Predict the mean and bounded log variance for one target."""
    def __init__(self, mu_dropout=0.1, sigma_dropout=0.1, log_var_min=-4.0, log_var_max=2.0):
        super().__init__()
        self.mu_head = NutritionRegressionHead(dropout=mu_dropout)
        self.sigma_head = NutritionRegressionHead(dropout=sigma_dropout)
        self.log_var_min = float(log_var_min)
        self.log_var_max = float(log_var_max)

    def forward(self, o1, o2, o3, o4):
        mu = self.mu_head(o1, o2, o3, o4).view(-1)
        raw_log_var = self.sigma_head(o1, o2, o3, o4).view(-1)
        log_var = torch.clamp(raw_log_var, min=self.log_var_min, max=self.log_var_max)
        sigma = torch.exp(0.5 * log_var)
        return mu, sigma, log_var

# One Gaussian regression head per nutrition target.
calories_head = ParallelGaussianHead(mu_dropout=0.1, sigma_dropout=0.1, log_var_min=args.log_var_min, log_var_max=args.log_var_max)
mass_head = ParallelGaussianHead(mu_dropout=0.1, sigma_dropout=0.1, log_var_min=args.log_var_min, log_var_max=args.log_var_max)
fat_head = ParallelGaussianHead(mu_dropout=0.1, sigma_dropout=0.1, log_var_min=args.log_var_min, log_var_max=args.log_var_max)
carb_head = ParallelGaussianHead(mu_dropout=0.05, sigma_dropout=0.05, log_var_min=args.log_var_min, log_var_max=args.log_var_max)
protein_head = ParallelGaussianHead(mu_dropout=0.1, sigma_dropout=0.1, log_var_min=args.log_var_min, log_var_max=args.log_var_max)

# Trainable task log-uncertainties.
log_eta = nn.Parameter(torch.zeros(5, dtype=torch.float32))

# Pretrained backbone weights
pth_path = args.pretrained_root
swin_path = torch.load(os.path.join(pth_path, "swin_base_patch4_window12_384_22k.pth"), map_location='cpu')
convnext_path = torch.load(os.path.join(pth_path, "convnext_small_22k_1k_384.pth"), map_location='cpu')

# SwinTransformer
pretrained_dict = swin_path['model']
model_dict = backbone.state_dict()
new_state_dict = OrderedDict()
for k, v in pretrained_dict.items():
    name = k[7:] if k.startswith('module') else k
    if name in model_dict:
        new_state_dict[name] = v
model_dict.update(new_state_dict)
backbone.load_state_dict(model_dict)

# ConvNeXt
pretrained_dict2 = convnext_path['model']
model_dict2 = backbone2.state_dict()
new_state_dict2 = OrderedDict()
for k, v in pretrained_dict2.items():
    name = k[7:] if k.startswith('module') else k
    if name in model_dict2:
        new_state_dict2[name] = v
model_dict2.update(new_state_dict2)
backbone2.load_state_dict(model_dict2)

backbone = backbone.to(device)
backbone2 = backbone2.to(device)
net_cat = net_cat.to(device)
net_dino = net_dino.to(device)
image_clip = image_clip.to(device)
text_encoder = text_encoder.to(device)
text_ca = text_ca.to(device)
reliability_scorer = reliability_scorer.to(device)
reasoning_branch = reasoning_branch.to(device)
calories_head = calories_head.to(device)
mass_head = mass_head.to(device)
fat_head = fat_head.to(device)
carb_head = carb_head.to(device)
protein_head = protein_head.to(device)
# Keep log_eta as a leaf Parameter on target device for optimizer.
log_eta = nn.Parameter(log_eta.detach().to(device))

if args.freeze_backbone:
    for p in backbone.parameters():
        p.requires_grad = False
    for p in backbone2.parameters():
        p.requires_grad = False
    log("[CONFIG] freeze_backbone=ON (backbone, backbone2 frozen)")
else:
    log("[CONFIG] freeze_backbone=OFF")

log(f"[CONFIG] GeoRCA init kwargs: {georca_kwargs if len(georca_kwargs) > 0 else '{}'}")
log(
    f"[CONFIG] reliability_tau={args.reliability_tau} | "
    f"reliability_hidden_dim={args.reliability_hidden_dim} | "
    f"reliability_dropout={args.reliability_dropout}"
)
log(
    f"[CONFIG] visible_hidden_branch=ON | "
    f"slot_dim={args.reasoning_slot_dim} | "
    f"visible_slots={args.num_visible_slots} | "
    f"hidden_slots={args.num_hidden_slots} | "
    f"reasoning_hidden_dim={args.reasoning_hidden_dim} | "
    f"reasoning_dropout={args.reasoning_dropout} | "
    f"lambda_slot_div={args.lambda_slot_div} | "
    f"lambda_slot_inter={args.lambda_slot_inter} | "
    f"lambda_delta_reg={args.lambda_delta_reg}"
)

optimizer = torch.optim.Adam([
    {'params': [p for p in backbone.parameters() if p.requires_grad], 'lr': args.lr_backbone, 'weight_decay': 1e-4},
    {'params': [p for p in backbone2.parameters() if p.requires_grad], 'lr': args.lr_backbone, 'weight_decay': 1e-4},
    {'params': [p for p in net_cat.parameters() if p.requires_grad], 'lr': args.lr_mm_fusion, 'weight_decay': 1e-4},
    {'params': [p for p in text_encoder.parameters() if p.requires_grad], 'lr': args.lr_text, 'weight_decay': 1e-4},
    {'params': [p for p in text_ca.parameters() if p.requires_grad], 'lr': args.lr_text, 'weight_decay': 1e-4},
    {'params': [p for p in reliability_scorer.parameters() if p.requires_grad], 'lr': args.lr_text, 'weight_decay': 1e-4},
    {'params': [p for p in reasoning_branch.parameters() if p.requires_grad], 'lr': args.lr_text, 'weight_decay': 1e-4},
    {'params': [p for p in calories_head.parameters() if p.requires_grad], 'lr': args.lr_head},
    {'params': [p for p in mass_head.parameters() if p.requires_grad], 'lr': args.lr_head},
    {'params': [p for p in fat_head.parameters() if p.requires_grad], 'lr': args.lr_head},
    {'params': [p for p in carb_head.parameters() if p.requires_grad], 'lr': args.lr_head},
    {'params': [p for p in protein_head.parameters() if p.requires_grad], 'lr': args.lr_head},
    {'params': [log_eta], 'lr': args.lr_head},
])

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=2e-6)

def _module_grad_norm(m: nn.Module) -> float:
    total = 0.0
    for p in m.parameters():
        if p.grad is None:
            continue
        g = p.grad.detach()
        total += float(g.float().norm(2).item() ** 2)
    return float(total ** 0.5)

def _fmt_floats(xs) -> str:
    try:
        return ",".join([f"{float(x):.3f}" for x in xs])
    except Exception:
        return str(xs)

def _all_grads_finite(mods) -> bool:
    for m in mods:
        for p in m.parameters():
            if p.grad is None:
                continue
            if not torch.isfinite(p.grad).all().item():
                return False
    return True

def _all_params_finite(mods) -> bool:
    for m in mods:
        for p in m.parameters():
            if not torch.isfinite(p.data).all().item():
                return False
    return True

def _batch_pmae(mu: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    ae_sum = (mu - target).abs().sum()
    denom = target.sum().clamp_min(eps)
    return ae_sum / denom

def _gaussian_nll(mu: torch.Tensor, sigma: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # 0.5 * ((y-mu)^2 / sigma^2 + log(sigma^2))
    var = sigma.pow(2)
    return 0.5 * (((target - mu).pow(2) / var) + torch.log(var)).mean()

def _task_uncertainty_loss(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    target: torch.Tensor,
    eta_t: torch.Tensor,
    lambda_p: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nll_t = _gaussian_nll(mu, sigma, target)
    pmae_t = _batch_pmae(mu, target)
    loss_t = torch.exp(-eta_t) * (nll_t + float(lambda_p) * pmae_t) + eta_t
    return loss_t, nll_t, pmae_t

def _to_unit_map(feat: torch.Tensor) -> torch.Tensor:
    m = feat.detach().float().abs().mean(dim=0, keepdim=True).unsqueeze(0)  # [1,1,H,W]
    m = F.interpolate(m, size=(384, 384), mode='bilinear', align_corners=False).squeeze(0).squeeze(0)
    mn = float(m.min().item())
    mx = float(m.max().item())
    if mx - mn < 1e-8:
        return torch.zeros_like(m)
    return (m - mn) / (mx - mn + 1e-8)

def _save_map_png(x: torch.Tensor, out_path: str) -> None:
    arr = (x.clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(out_path)

def _denorm_rgb(x: torch.Tensor) -> torch.Tensor:
    # x: [3,H,W] normalized by ImageNet stats
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(3, 1, 1)
    y = x.detach().float() * std + mean
    return y.clamp(0.0, 1.0)

def _save_overlay_png(base_rgb: torch.Tensor, heat: torch.Tensor, out_path: str, alpha: float = 0.45) -> None:
    """
    base_rgb: [3,H,W] in [0,1]
    heat: [H,W] in [0,1]
    """
    base = (base_rgb.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
    h = heat.clamp(0, 1).cpu().numpy()
    # simple red-yellow heat tint without extra deps
    heat_rgb = np.zeros_like(base, dtype=np.float32)
    heat_rgb[..., 0] = h * 255.0                    # R
    heat_rgb[..., 1] = np.clip((h - 0.4) / 0.6, 0, 1) * 180.0  # G
    heat_rgb[..., 2] = 0.0                          # B
    out = (1.0 - alpha) * base.astype(np.float32) + alpha * heat_rgb
    out = np.clip(out, 0, 255).astype(np.uint8)
    Image.fromarray(out, mode="RGB").save(out_path)

def save_epoch_ca_visualization(epoch: int) -> None:
    if args.save_ca_vis_every <= 0 or ((epoch + 1) % args.save_ca_vis_every != 0):
        return
    if len(testloader) == 0:
        return
    vis_dir = os.path.join(exp_dir, "ca_vis")
    check_dirs(vis_dir)

    backbone.eval()
    backbone2.eval()
    net_cat.eval()
    net_dino.eval()
    image_clip.eval()
    text_encoder.eval()
    text_ca.eval()
    reliability_scorer.eval()

    try:
        x = next(iter(testloader))
    except Exception as e:
        log(f"[WARN][vis] failed to fetch test batch: {e}")
        return

    with torch.no_grad():
        inputs = x[0].to(device)
        inputs_rgbd = x[7].to(device)
        rgd_dino = x[9].to(device)
        ingredient_texts = x[10]
        depth_raw = x[11].to(device)

        rgb_feats = backbone(inputs)
        rgbd_feats = backbone2(inputs_rgbd)
        r1, r2, r3, r4 = rgb_feats[1], rgb_feats[2], rgb_feats[3], rgb_feats[4]
        d1, d2, d3, d4 = rgbd_feats[0], rgbd_feats[1], rgbd_feats[2], rgbd_feats[3]
        clip = image_clip(inputs)
        dino_feature = net_dino(rgd_dino)
        o1, o2, o3, o4 = net_cat([r1, r2, r3, r4], [d1, d2, d3, d4], clip, dino_feature, depth_raw=depth_raw)
        pre = [o1, o2, o3, o4]

        ingredient_vecs, ingredient_pad_mask = text_encoder(ingredient_texts)
        visual_context = o4.flatten(2).mean(dim=-1)
        reliability_logits = reliability_scorer(
            ingredient_vecs,
            pad_mask=ingredient_pad_mask,
            visual_context=visual_context,
        )
        o1, o2, o3, o4 = text_ca(
            o1, o2, o3, o4, ingredient_vecs, ingredient_pad_mask, reliability_logits
        )
        post = [o1, o2, o3, o4]
        base_rgb = _denorm_rgb(inputs[0])
        base_path = os.path.join(vis_dir, f"epoch_{epoch+1:03d}_input.png")
        Image.fromarray((base_rgb.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8), mode="RGB").save(base_path)

        for i, (a, b) in enumerate(zip(pre, post), start=1):
            pre_map = _to_unit_map(a[0])
            post_map = _to_unit_map(b[0])
            delta_map = _to_unit_map((b[0] - a[0]))
            base = os.path.join(vis_dir, f"epoch_{epoch+1:03d}_s{i}")
            _save_map_png(pre_map, base + "_pre.png")
            _save_map_png(post_map, base + "_post.png")
            _save_map_png(delta_map, base + "_delta.png")
            _save_overlay_png(base_rgb, pre_map, base + "_pre_overlay.png")
            _save_overlay_png(base_rgb, post_map, base + "_post_overlay.png")
            _save_overlay_png(base_rgb, delta_map, base + "_delta_overlay.png")
    log(f"[VIS] saved CA maps to: {vis_dir} (epoch={epoch+1})")

trainloader, testloader = _build_text_dataloaders()
log(f"Train batches: {len(trainloader)} | Train samples: {len(trainloader.dataset)}")
log(f"Test  batches: {len(testloader)} | Test  samples: {len(testloader.dataset)}")

def train(epoch):
    backbone.train()
    backbone2.train()
    net_cat.train()
    net_dino.eval()
    image_clip.eval()
    # 77 encoder stays eval/frozen; prompt encoder can train prompt params while CLIP base remains frozen.
    if text_encoder_trainable:
        text_encoder.train()
    else:
        text_encoder.eval()
    text_ca.train()
    reliability_scorer.train()
    reasoning_branch.train()
    calories_head.train()
    mass_head.train()
    fat_head.train()
    carb_head.train()
    protein_head.train()

    train_loss = 0
    calories_loss = 0
    mass_loss = 0
    fat_loss = 0
    carb_loss = 0
    protein_loss = 0
    calories_nll = 0
    mass_nll = 0
    fat_nll = 0
    carb_nll = 0
    protein_nll = 0
    reliability_mean = 0.0
    text_score_mean = 0.0
    visual_score_mean = 0.0
    task_rel_mean = 0.0
    branch_gate_mean = 0.0
    branch_delta_mean = 0.0
    branch_slot_div_mean = 0.0
    branch_slot_inter_mean = 0.0

    calories_ae = 0
    mass_ae = 0
    fat_ae = 0
    carb_ae = 0
    protein_ae = 0

    calories_sum = 0
    mass_sum = 0
    fat_sum = 0
    carb_sum = 0
    protein_sum = 0

    grad_track = bool(
        args.log_grads_every
        and args.log_grads_every > 0
        and (epoch + 1) % args.log_grads_every == 0
    )
    grad_sum = {}
    grad_max = {}
    grad_steps = 0
    valid_batches = 0

    def _accum_grad(name: str, m: nn.Module) -> None:
        g = _module_grad_norm(m)
        grad_sum[name] = grad_sum.get(name, 0.0) + float(g)
        grad_max[name] = max(grad_max.get(name, 0.0), float(g))

    epoch_iterator = tqdm(
        trainloader,
        desc="Training",
        bar_format="{l_bar}{r_bar}",
        dynamic_ncols=True,
        leave=False,
        disable=not args.show_progress,
    )
    for batch_idx, x in enumerate(epoch_iterator):
        inputs = x[0].to(device)
        dish_ids = x[1]
        total_calories = x[2].to(device).float()
        total_mass = x[3].to(device).float()
        total_fat = x[4].to(device).float()
        total_carb = x[5].to(device).float()
        total_protein = x[6].to(device).float()
        inputs_rgbd = x[7].to(device)
        rgd_dino = x[9].to(device)
        ingredient_texts = x[10]  # list of ingredient strings
        depth_raw = x[11].to(device)

        optimizer.zero_grad()

        # Extract visual features.
        rgb_feats = backbone(inputs)
        rgbd_feats = backbone2(inputs_rgbd)
        r1, r2, r3, r4 = rgb_feats[1], rgb_feats[2], rgb_feats[3], rgb_feats[4]
        d1, d2, d3, d4 = rgbd_feats[0], rgbd_feats[1], rgbd_feats[2], rgbd_feats[3]
        with torch.no_grad():
            clip = image_clip(inputs)
            dino_feature = net_dino(rgd_dino)
        o1, o2, o3, o4 = net_cat([r1, r2, r3, r4], [d1, d2, d3, d4], clip, dino_feature, depth_raw=depth_raw)

        # Encode ingredients and apply reliability-aware cross-attention.
        ingredient_vecs, ingredient_pad_mask = text_encoder(ingredient_texts)
        visual_context = o4.flatten(2).mean(dim=-1)
        reliability_logits, reliability_parts = reliability_scorer(
            ingredient_vecs,
            pad_mask=ingredient_pad_mask,
            visual_context=visual_context,
            return_components=True,
        )
        o1, o2, o3, o4 = text_ca(
            o1, o2, o3, o4, ingredient_vecs, ingredient_pad_mask, reliability_logits
        )
        delta_y, branch_aux = reasoning_branch(o4, ingredient_vecs, ingredient_pad_mask)
        targets = [total_calories.view(-1), total_mass.view(-1), total_fat.view(-1), total_carb.view(-1), total_protein.view(-1)]
        mus = [None] * 5
        sigmas = [None] * 5
        log_vars = [None] * 5
        mus[0], sigmas[0], log_vars[0] = calories_head(o1, o2, o3, o4)
        mus[1], sigmas[1], log_vars[1] = mass_head(o1, o2, o3, o4)
        mus[2], sigmas[2], log_vars[2] = fat_head(o1, o2, o3, o4)
        mus[3], sigmas[3], log_vars[3] = carb_head(o1, o2, o3, o4)
        mus[4], sigmas[4], log_vars[4] = protein_head(o1, o2, o3, o4)
        for i in range(5):
            mus[i] = mus[i] + delta_y[:, i]
        if (
            not all(torch.isfinite(y).all().item() for y in mus)
            or not all(torch.isfinite(s).all().item() for s in sigmas)
            or not all(torch.isfinite(v).all().item() for v in log_vars)
        ):
            log(f"[WARN][train] non-finite head output at epoch={epoch+1}, batch={batch_idx+1}, dish={dish_ids}")
            continue

        loss_terms = [None] * 5
        nll_terms = [None] * 5
        pmae_terms = [None] * 5
        for i in range(5):
            loss_terms[i], nll_terms[i], pmae_terms[i] = _task_uncertainty_loss(
                mu=mus[i],
                sigma=sigmas[i],
                target=targets[i],
                eta_t=log_eta[i],
                lambda_p=args.lambda_p,
            )

        loss_total = (
            sum(loss_terms)
            + float(args.lambda_slot_div) * branch_aux["slot_diversity_loss"]
            + float(args.lambda_slot_inter) * branch_aux["slot_inter_loss"]
            + float(args.lambda_delta_reg) * branch_aux["delta_l2_loss"]
        )
        if not torch.isfinite(loss_total).all().item():
            log(f"[WARN][train] non-finite total loss at epoch={epoch+1}, batch={batch_idx+1}, dish={dish_ids}")
            continue
        loss_total.backward()
        prediction_heads = [calories_head, mass_head, fat_head, carb_head, protein_head]
        train_modules = [
            backbone,
            backbone2,
            net_cat,
            text_ca,
            reliability_scorer,
            reasoning_branch,
            *prediction_heads,
        ]
        if text_encoder_trainable:
            train_modules.append(text_encoder)
        if not _all_grads_finite(train_modules):
            log(f"[WARN][train] non-finite gradients at epoch={epoch+1}, batch={batch_idx+1}, skip step")
            optimizer.zero_grad(set_to_none=True)
            continue
        if not torch.isfinite(log_eta.grad).all().item():
            log(f"[WARN][train] non-finite log_eta grad at epoch={epoch+1}, batch={batch_idx+1}, skip step")
            optimizer.zero_grad(set_to_none=True)
            continue
        if args.grad_clip and args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                [
                    *[p for p in backbone.parameters() if p.requires_grad],
                    *[p for p in backbone2.parameters() if p.requires_grad],
                    *[p for p in net_cat.parameters() if p.requires_grad],
                    *[p for p in text_ca.parameters() if p.requires_grad],
                    *[p for p in reliability_scorer.parameters() if p.requires_grad],
                    *[p for p in reasoning_branch.parameters() if p.requires_grad],
                    *[
                        p
                        for head in prediction_heads
                        for p in head.parameters()
                        if p.requires_grad
                    ],
                    *[p for p in text_encoder.parameters() if p.requires_grad],
                    log_eta,
                ],
                max_norm=float(args.grad_clip),
            )

        if grad_track:
            _accum_grad("backbone", backbone)
            _accum_grad("backbone2", backbone2)
            _accum_grad("net_cat", net_cat)
            _accum_grad("text_encoder", text_encoder)
            _accum_grad("text_ca", text_ca)
            _accum_grad("reliability", reliability_scorer)
            _accum_grad("reasoning", reasoning_branch)
            _accum_grad("calories_head", calories_head)
            _accum_grad("mass_head", mass_head)
            _accum_grad("fat_head", fat_head)
            _accum_grad("carb_head", carb_head)
            _accum_grad("protein_head", protein_head)
            grad_steps += 1

        optimizer.step()
        if not _all_params_finite(train_modules):
            raise RuntimeError(f"Non-finite parameters detected after optimizer.step at epoch={epoch+1}, batch={batch_idx+1}")
        if not torch.isfinite(log_eta).all().item():
            raise RuntimeError(f"Non-finite log_eta detected after optimizer.step at epoch={epoch+1}, batch={batch_idx+1}")
        valid_batches += 1

        train_loss += loss_total.item()
        calories_loss += pmae_terms[0].item()
        mass_loss += pmae_terms[1].item()
        fat_loss += pmae_terms[2].item()
        carb_loss += pmae_terms[3].item()
        protein_loss += pmae_terms[4].item()
        calories_nll += nll_terms[0].item()
        mass_nll += nll_terms[1].item()
        fat_nll += nll_terms[2].item()
        carb_nll += nll_terms[3].item()
        protein_nll += nll_terms[4].item()
        _valid = ~ingredient_pad_mask  # [B, N]
        _valid_f = _valid.to(reliability_logits.dtype)
        _valid_count = _valid_f.sum().clamp(min=1.0)
        reliability_mean += (reliability_logits.detach().sigmoid() * _valid_f).sum().item() / _valid_count.item()
        text_score_mean += (reliability_parts["text_score"].detach() * _valid_f).sum().item() / _valid_count.item()
        visual_score_mean += (reliability_parts["visual_score"].detach() * _valid_f).sum().item() / _valid_count.item()
        _task_valid = _valid_f.unsqueeze(-1)  # [B, N, 1]
        _task_count = _task_valid.sum().clamp(min=1.0)
        task_rel_mean += (reliability_parts["task_relevance"].detach() * _task_valid).sum().item() / _task_count.item()
        branch_gate_mean += branch_aux["gate_mean"].detach().item()
        branch_delta_mean += branch_aux["delta_abs_mean"].detach().item()
        branch_slot_div_mean += branch_aux["slot_diversity_loss"].detach().item()
        branch_slot_inter_mean += branch_aux["slot_inter_loss"].detach().item()

        calories_ae += F.l1_loss(mus[0], total_calories.view(-1), reduction='sum').item()
        mass_ae += F.l1_loss(mus[1], total_mass.view(-1), reduction='sum').item()
        fat_ae += F.l1_loss(mus[2], total_fat.view(-1), reduction='sum').item()
        carb_ae += F.l1_loss(mus[3], total_carb.view(-1), reduction='sum').item()
        protein_ae += F.l1_loss(mus[4], total_protein.view(-1), reduction='sum').item()

        calories_sum += total_calories.sum().item()
        mass_sum += total_mass.sum().item()
        fat_sum += total_fat.sum().item()
        carb_sum += total_carb.sum().item()
        protein_sum += total_protein.sum().item()

        epoch_iterator.set_postfix({
            'loss': f'{loss_total.item():.4f}',
            'sigma': f'{torch.cat(sigmas, dim=0).mean().item():.3f}',
        })

    num_batches = valid_batches if valid_batches > 0 else 1
    eps = 1e-8
    calories_pmae = calories_ae / (calories_sum + eps)
    mass_pmae = mass_ae / (mass_sum + eps)
    fat_pmae = fat_ae / (fat_sum + eps)
    carb_pmae = carb_ae / (carb_sum + eps)
    protein_pmae = protein_ae / (protein_sum + eps)
    pmae_total = calories_pmae + mass_pmae + fat_pmae + carb_pmae + protein_pmae

    if grad_track and grad_steps > 0:
        eta_str = _fmt_floats(log_eta.detach().cpu().tolist())
        log(
            " | ".join([
                f"train epoch={epoch+1} grad_mean/max",
                f"eta=[{eta_str}]",
                f"backbone={grad_sum.get('backbone',0.0)/grad_steps:.3e}/{grad_max.get('backbone',0.0):.3e}",
                f"backbone2={grad_sum.get('backbone2',0.0)/grad_steps:.3e}/{grad_max.get('backbone2',0.0):.3e}",
                f"net_cat={grad_sum.get('net_cat',0.0)/grad_steps:.3e}/{grad_max.get('net_cat',0.0):.3e}",
                f"text_encoder={grad_sum.get('text_encoder',0.0)/grad_steps:.3e}/{grad_max.get('text_encoder',0.0):.3e}",
                f"text_ca={grad_sum.get('text_ca',0.0)/grad_steps:.3e}/{grad_max.get('text_ca',0.0):.3e}",
                f"reliability={grad_sum.get('reliability',0.0)/grad_steps:.3e}/{grad_max.get('reliability',0.0):.3e}",
                f"reasoning={grad_sum.get('reasoning',0.0)/grad_steps:.3e}/{grad_max.get('reasoning',0.0):.3e}",
                f"cal_head={grad_sum.get('calories_head',0.0)/grad_steps:.3e}/{grad_max.get('calories_head',0.0):.3e}",
                f"mass_head={grad_sum.get('mass_head',0.0)/grad_steps:.3e}/{grad_max.get('mass_head',0.0):.3e}",
                f"fat_head={grad_sum.get('fat_head',0.0)/grad_steps:.3e}/{grad_max.get('fat_head',0.0):.3e}",
                f"carb_head={grad_sum.get('carb_head',0.0)/grad_steps:.3e}/{grad_max.get('carb_head',0.0):.3e}",
                f"protein_head={grad_sum.get('protein_head',0.0)/grad_steps:.3e}/{grad_max.get('protein_head',0.0):.3e}",
            ])
        )

    return {
        'train_loss': train_loss / num_batches,
        'calories_loss': calories_loss / num_batches,
        'mass_loss': mass_loss / num_batches,
        'fat_loss': fat_loss / num_batches,
        'carb_loss': carb_loss / num_batches,
        'protein_loss': protein_loss / num_batches,
        'calories_nll': calories_nll / num_batches,
        'mass_nll': mass_nll / num_batches,
        'fat_nll': fat_nll / num_batches,
        'carb_nll': carb_nll / num_batches,
        'protein_nll': protein_nll / num_batches,
        'pmae_total': pmae_total,
        'reliability_mean': reliability_mean / num_batches,
        'text_score_mean': text_score_mean / num_batches,
        'visual_score_mean': visual_score_mean / num_batches,
        'task_rel_mean': task_rel_mean / num_batches,
        'branch_gate_mean': branch_gate_mean / num_batches,
        'branch_delta_mean': branch_delta_mean / num_batches,
        'branch_slot_div_mean': branch_slot_div_mean / num_batches,
        'branch_slot_inter_mean': branch_slot_inter_mean / num_batches,
        'eta': log_eta.detach().cpu().tolist(),
    }

def test(epoch):
    global best_loss
    backbone.eval()
    backbone2.eval()
    net_cat.eval()
    net_dino.eval()
    image_clip.eval()
    text_encoder.eval()
    text_ca.eval()
    reliability_scorer.eval()
    reasoning_branch.eval()
    calories_head.eval()
    mass_head.eval()
    fat_head.eval()
    carb_head.eval()
    protein_head.eval()

    calories_ae = 0
    mass_ae = 0
    fat_ae = 0
    carb_ae = 0
    protein_ae = 0

    calories_sum = 0
    mass_sum = 0
    fat_sum = 0
    carb_sum = 0
    protein_sum = 0

    epoch_iterator = tqdm(
        testloader,
        desc="Evaluating",
        bar_format="{l_bar}{r_bar}",
        dynamic_ncols=True,
        leave=False,
        disable=not args.show_progress,
    )
    test_loss = 0
    valid_eval_batches = 0
    collect_topk = bool(
        args.topk_test_every
        and args.topk_test_every > 0
        and (epoch + 1) % args.topk_test_every == 0
    )
    worst_rows = []
    sigma_avg_acc = 0.0
    reliability_mean = 0.0
    text_score_mean = 0.0
    visual_score_mean = 0.0
    task_rel_mean = 0.0
    branch_gate_mean = 0.0
    branch_delta_mean = 0.0
    branch_slot_div_mean = 0.0
    branch_slot_inter_mean = 0.0
    with torch.no_grad():
        for batch_idx, x in enumerate(epoch_iterator):
            inputs = x[0].to(device)
            dish_ids = x[1]
            total_calories = x[2].to(device).float()
            total_mass = x[3].to(device).float()
            total_fat = x[4].to(device).float()
            total_carb = x[5].to(device).float()
            total_protein = x[6].to(device).float()
            inputs_rgbd = x[7].to(device)
            rgd_dino = x[9].to(device)
            ingredient_texts = x[10]
            depth_raw = x[11].to(device)

            rgb_feats = backbone(inputs)
            rgbd_feats = backbone2(inputs_rgbd)
            r1, r2, r3, r4 = rgb_feats[1], rgb_feats[2], rgb_feats[3], rgb_feats[4]
            d1, d2, d3, d4 = rgbd_feats[0], rgbd_feats[1], rgbd_feats[2], rgbd_feats[3]
            clip = image_clip(inputs)
            dino_feature = net_dino(rgd_dino)
            o1, o2, o3, o4 = net_cat([r1, r2, r3, r4], [d1, d2, d3, d4], clip, dino_feature, depth_raw=depth_raw)
            ingredient_vecs, ingredient_pad_mask = text_encoder(ingredient_texts)
            visual_context = o4.flatten(2).mean(dim=-1)
            reliability_logits, reliability_parts = reliability_scorer(
                ingredient_vecs,
                pad_mask=ingredient_pad_mask,
                visual_context=visual_context,
                return_components=True,
            )
            o1, o2, o3, o4 = text_ca(
                o1, o2, o3, o4, ingredient_vecs, ingredient_pad_mask, reliability_logits
            )
            delta_y, branch_aux = reasoning_branch(o4, ingredient_vecs, ingredient_pad_mask)
            targets = [total_calories.view(-1), total_mass.view(-1), total_fat.view(-1), total_carb.view(-1), total_protein.view(-1)]
            mus = [None] * 5
            sigmas = [None] * 5
            log_vars = [None] * 5
            mus[0], sigmas[0], log_vars[0] = calories_head(o1, o2, o3, o4)
            mus[1], sigmas[1], log_vars[1] = mass_head(o1, o2, o3, o4)
            mus[2], sigmas[2], log_vars[2] = fat_head(o1, o2, o3, o4)
            mus[3], sigmas[3], log_vars[3] = carb_head(o1, o2, o3, o4)
            mus[4], sigmas[4], log_vars[4] = protein_head(o1, o2, o3, o4)
            for i in range(5):
                mus[i] = mus[i] + delta_y[:, i]
            if (
                not all(torch.isfinite(y).all().item() for y in mus)
                or not all(torch.isfinite(s).all().item() for s in sigmas)
                or not all(torch.isfinite(v).all().item() for v in log_vars)
            ):
                log(f"[WARN][test] non-finite head output at epoch={epoch+1}, batch={batch_idx+1}, dish={dish_ids}")
                continue
            loss_terms = [None] * 5
            for i in range(5):
                loss_terms[i], _, _ = _task_uncertainty_loss(
                    mu=mus[i],
                    sigma=sigmas[i],
                    target=targets[i],
                    eta_t=log_eta[i],
                    lambda_p=args.lambda_p,
                )
            sigma_bar = torch.cat(sigmas, dim=0).mean()
            batch_test_loss = (
                sum(loss_terms)
                + float(args.lambda_slot_div) * branch_aux["slot_diversity_loss"]
                + float(args.lambda_slot_inter) * branch_aux["slot_inter_loss"]
                + float(args.lambda_delta_reg) * branch_aux["delta_l2_loss"]
            )
            if not torch.isfinite(batch_test_loss).all().item():
                log(f"[WARN][test] non-finite loss at epoch={epoch+1}, batch={batch_idx+1}, dish={dish_ids}")
                continue
            test_loss += batch_test_loss.item()
            sigma_avg_acc += sigma_bar.item()
            _valid = ~ingredient_pad_mask  # [B, N]
            _valid_f = _valid.to(reliability_logits.dtype)
            _valid_count = _valid_f.sum().clamp(min=1.0)
            reliability_mean += (reliability_logits.sigmoid() * _valid_f).sum().item() / _valid_count.item()
            text_score_mean += (reliability_parts["text_score"].detach() * _valid_f).sum().item() / _valid_count.item()
            visual_score_mean += (reliability_parts["visual_score"].detach() * _valid_f).sum().item() / _valid_count.item()
            _task_valid = _valid_f.unsqueeze(-1)  # [B, N, 1]
            _task_count = _task_valid.sum().clamp(min=1.0)
            task_rel_mean += (reliability_parts["task_relevance"].detach() * _task_valid).sum().item() / _task_count.item()
            branch_gate_mean += branch_aux["gate_mean"].detach().item()
            branch_delta_mean += branch_aux["delta_abs_mean"].detach().item()
            branch_slot_div_mean += branch_aux["slot_diversity_loss"].detach().item()
            branch_slot_inter_mean += branch_aux["slot_inter_loss"].detach().item()
            valid_eval_batches += 1

            if collect_topk:
                errors = [
                    (mu.view(-1) - target.view(-1)).abs().detach().cpu().tolist()
                    for mu, target in zip(mus, targets)
                ]
                for i in range(len(errors[0])):
                    did = dish_ids[i] if isinstance(dish_ids, (list, tuple)) else str(dish_ids)
                    worst_rows.append((str(did), *(float(error[i]) for error in errors)))

            calories_ae += F.l1_loss(mus[0], total_calories.view(-1), reduction='sum').item()
            mass_ae += F.l1_loss(mus[1], total_mass.view(-1), reduction='sum').item()
            fat_ae += F.l1_loss(mus[2], total_fat.view(-1), reduction='sum').item()
            carb_ae += F.l1_loss(mus[3], total_carb.view(-1), reduction='sum').item()
            protein_ae += F.l1_loss(mus[4], total_protein.view(-1), reduction='sum').item()

            calories_sum += total_calories.sum().item()
            mass_sum += total_mass.sum().item()
            fat_sum += total_fat.sum().item()
            carb_sum += total_carb.sum().item()
            protein_sum += total_protein.sum().item()

            if (batch_idx + 1) % 50 == 0 or batch_idx + 1 == len(testloader):
                eps = 1e-8
                calories_pmae_running = calories_ae / (calories_sum + eps)
                mass_pmae_running = mass_ae / (mass_sum + eps)
                fat_pmae_running = fat_ae / (fat_sum + eps)
                carb_pmae_running = carb_ae / (carb_sum + eps)
                protein_pmae_running = protein_ae / (protein_sum + eps)
                loss_pmae_running = (
                    calories_pmae_running + mass_pmae_running + fat_pmae_running + carb_pmae_running + protein_pmae_running
                )
                epoch_iterator.set_postfix({'pmae': f'{loss_pmae_running * 100:.2f}%'})

        eps = 1e-8
        calories_mae = calories_ae / max(len(testloader.dataset), 1)
        calories_pmae = calories_ae / (calories_sum + eps)
        mass_mae = mass_ae / max(len(testloader.dataset), 1)
        mass_pmae = mass_ae / (mass_sum + eps)
        fat_mae = fat_ae / max(len(testloader.dataset), 1)
        fat_pmae = fat_ae / (fat_sum + eps)
        carb_mae = carb_ae / max(len(testloader.dataset), 1)
        carb_pmae = carb_ae / (carb_sum + eps)
        protein_mae = protein_ae / max(len(testloader.dataset), 1)
        protein_pmae = protein_ae / (protein_sum + eps)
        loss_pmae = calories_pmae + mass_pmae + fat_pmae + carb_pmae + protein_pmae
        if valid_eval_batches == 0:
            loss_pmae = float("inf")

        epoch_iterator.set_postfix({'pmae': f'{loss_pmae * 100:.2f}%'})

    if collect_topk:
        eps = 1e-8
        den0 = float(calories_sum) + eps
        den1 = float(mass_sum) + eps
        den2 = float(fat_sum) + eps
        den3 = float(carb_sum) + eps
        den4 = float(protein_sum) + eps
        scored = []
        for did, a0, a1, a2, a3, a4 in worst_rows:
            c0 = a0 / den0
            c1 = a1 / den1
            c2 = a2 / den2
            c3 = a3 / den3
            c4 = a4 / den4
            score = c0 + c1 + c2 + c3 + c4
            scored.append((score, did, c0, c1, c2, c3, c4))
        scored.sort(key=lambda x: x[0], reverse=True)
        k = int(args.topk_test_k) if args.topk_test_k else 100
        k = max(1, min(k, len(scored)))
        log("")
        log(f"[Top-{k}] Worst test dishes at epoch={epoch+1} (rank by contribution to dataset PMAE)")
        log("format: score(%) | dish_id | cal%,mass%,fat%,carb%,prot%   (sum over all dishes ~= Test PMAE%)")
        for row in scored[:k]:
            score, did, c0, c1, c2, c3, c4 = row
            log(f"{score*100:.4f} | {did} | {c0*100:.4f},{c1*100:.4f},{c2*100:.4f},{c3*100:.4f},{c4*100:.4f}")

    if valid_eval_batches > 0 and best_loss > loss_pmae:
        best_loss = loss_pmae
        log('===== Saving best checkpoint.. =====')
        state = {
            'backbone': backbone.state_dict(),
            'backbone2': backbone2.state_dict(),
            'net_cat': net_cat.state_dict(),
            'text_encoder': text_encoder.state_dict(),
            'text_ca': text_ca.state_dict(),
            'reliability_scorer': reliability_scorer.state_dict(),
            'reasoning_branch': reasoning_branch.state_dict(),
            'calories_head': calories_head.state_dict(),
            'mass_head': mass_head.state_dict(),
            'fat_head': fat_head.state_dict(),
            'carb_head': carb_head.state_dict(),
            'protein_head': protein_head.state_dict(),
            'log_eta': log_eta.detach().cpu(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
            'best_loss': best_loss,
        }
        torch.save(state, os.path.join(exp_dir, "ckpt_best.pth"))
        log(f"Saved: {os.path.join(exp_dir, 'ckpt_best.pth')} | Best PMAE: {best_loss * 100:.2f}%")

    return {
        'test_loss': test_loss / (valid_eval_batches if valid_eval_batches > 0 else 1),
        'pmae_total': loss_pmae,
        'pmae_calories': calories_pmae,
        'pmae_mass': mass_pmae,
        'pmae_fat': fat_pmae,
        'pmae_carb': carb_pmae,
        'pmae_protein': protein_pmae,
        'mae_calories': calories_mae,
        'mae_mass': mass_mae,
        'mae_fat': fat_mae,
        'mae_carb': carb_mae,
        'mae_protein': protein_mae,
        'sigma_mean': sigma_avg_acc / (valid_eval_batches if valid_eval_batches > 0 else 1),
        'reliability_mean': reliability_mean / (valid_eval_batches if valid_eval_batches > 0 else 1),
        'text_score_mean': text_score_mean / (valid_eval_batches if valid_eval_batches > 0 else 1),
        'visual_score_mean': visual_score_mean / (valid_eval_batches if valid_eval_batches > 0 else 1),
        'task_rel_mean': task_rel_mean / (valid_eval_batches if valid_eval_batches > 0 else 1),
        'branch_gate_mean': branch_gate_mean / (valid_eval_batches if valid_eval_batches > 0 else 1),
        'branch_delta_mean': branch_delta_mean / (valid_eval_batches if valid_eval_batches > 0 else 1),
        'branch_slot_div_mean': branch_slot_div_mean / (valid_eval_batches if valid_eval_batches > 0 else 1),
        'branch_slot_inter_mean': branch_slot_inter_mean / (valid_eval_batches if valid_eval_batches > 0 else 1),
    }

log(
    f"Total trainable params (M): "
    f"Swin={sum(p.numel() for p in backbone.parameters() if p.requires_grad)/1e6:.2f}, "
    f"ConvNeXt={sum(p.numel() for p in backbone2.parameters() if p.requires_grad)/1e6:.2f}, "
    f"MMFusion={sum(p.numel() for p in net_cat.parameters() if p.requires_grad)/1e6:.2f}, "
    f"TextEncoder={sum(p.numel() for p in text_encoder.parameters() if p.requires_grad)/1e6:.2f}, "
    f"TextCA={sum(p.numel() for p in text_ca.parameters() if p.requires_grad)/1e6:.2f}, "
    f"Reliability={sum(p.numel() for p in reliability_scorer.parameters() if p.requires_grad)/1e6:.2f}, "
    f"VHBranch={sum(p.numel() for p in reasoning_branch.parameters() if p.requires_grad)/1e6:.2f}, "
    f"Heads={sum(p.numel() for head in [calories_head, mass_head, fat_head, carb_head, protein_head] for p in head.parameters() if p.requires_grad)/1e6:.2f}"
)
log(f"Training epochs: {args.epochs}")

for epoch in range(args.epochs):
    train_metrics = train(epoch)
    test_metrics = test(epoch)
    save_epoch_ca_visualization(epoch)
    scheduler.step()
    for line in format_epoch_summary(
        epoch=epoch,
        total_epochs=args.epochs,
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        best_pmae=best_loss,
    ):
        log(line)

    if args.verbose_metrics:
        log(
            "Diagnostics(train) | "
            f"eta=[{_fmt_floats(train_metrics['eta'])}] | "
            f"reliability={train_metrics['reliability_mean']:.4f} | "
            f"gate={train_metrics['branch_gate_mean']:.4f} | "
            f"delta={train_metrics['branch_delta_mean']:.4f}"
        )
        log(
            "Diagnostics(test) | "
            f"sigma={test_metrics['sigma_mean']:.4f} | "
            f"reliability={test_metrics['reliability_mean']:.4f} | "
            f"gate={test_metrics['branch_gate_mean']:.4f} | "
            f"delta={test_metrics['branch_delta_mean']:.4f}"
        )

log("\n" + "=" * 60)
log("Training finished")
log(f"Best PMAE: {best_loss * 100:.2f}%")
log(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
log("=" * 60)
