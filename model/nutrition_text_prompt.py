import torch
import torch.nn as nn
from typing import Optional, Sequence, Tuple, List


class LearnableContext(nn.Module):
    def __init__(self, n_ctx=8, width=512):
        super().__init__()
        self.ctx = nn.Parameter(torch.empty(n_ctx, width))
        nn.init.normal_(self.ctx, std=0.02)

    def forward(self, batch_size):
        return self.ctx.unsqueeze(0).expand(batch_size, -1, -1)


class OpenCLIPIngredient77Encoder(nn.Module):
    """
    Encode ingredient text as independent CLIP 77-token inputs and return per-ingredient vectors.

    Input:
      - texts: list[str] where each item is a comma-separated ingredient list, e.g. "chicken, rice, salt"
        OR list[list[str]] where each inner list is ingredient strings.

    Output:
      - vecs: [B, N, width] (usually width=512), each ingredient -> 1xwidth vector (EOT feature after ln_final)
      - ingredient_pad_mask: [B, N] bool, True means PAD/ignore (no ingredient in that slot)

    Notes:
      - Each ingredient is tokenized independently to the model's context length (typically 77).
      - This returns the *pre-projection* width features, suitable for cross-attention as Q/K/V.
    """

    def __init__(
        self,
        model_name: str = "RN101",
        pretrained: str = "openai",
        *,
        device: Optional[torch.device] = None,
        freeze: bool = True,
        delimiter: str = ",",
    ) -> None:
        super().__init__()

        try:
            import open_clip  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "open_clip is required to use OpenCLIPIngredient77Encoder. "
                "Install it (e.g. `pip install open_clip_torch`) in your training environment."
            ) from e

        clip_model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.clip_model = clip_model
        self._tokenizer = open_clip.get_tokenizer(model_name)
        self.model_name = model_name
        self.pretrained = pretrained
        self.delimiter = delimiter

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.clip_model = self.clip_model.to(self.device)

        if freeze:
            self.clip_model.eval()
            for p in self.clip_model.parameters():
                p.requires_grad = False

    @property
    def context_length(self) -> int:
        return int(getattr(self.clip_model, "context_length"))

    @property
    def width(self) -> int:
        token_embedding = getattr(self.clip_model, "token_embedding")
        return int(getattr(token_embedding, "embedding_dim"))

    def _split(self, x: str) -> List[str]:
        parts = [p.strip() for p in str(x).split(self.delimiter)]
        return [p for p in parts if p]

    def _encode_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        tokens: [B, L] long
        returns per-row EOT feature after ln_final: [B, width]
        """
        token_embedding = getattr(self.clip_model, "token_embedding")
        positional_embedding = getattr(self.clip_model, "positional_embedding")
        transformer = getattr(self.clip_model, "transformer")
        ln_final = getattr(self.clip_model, "ln_final")

        x = token_embedding(tokens)  # [B, L, width]
        x = x + positional_embedding[: x.size(1)]
        x = x.permute(1, 0, 2)  # [L, B, width]

        attn_mask = getattr(self.clip_model, "attn_mask", None)
        if attn_mask is not None:
            try:
                x = transformer(x, attn_mask=attn_mask.to(device=x.device))
            except TypeError:
                x = transformer(x)
        else:
            x = transformer(x)

        x = x.permute(1, 0, 2)  # [B, L, width]
        x = ln_final(x)

        eot_idx = tokens.argmax(dim=-1)
        return x[torch.arange(x.size(0), device=x.device), eot_idx]  # [B, width]

    @torch.no_grad()
    def forward(
        self,
        texts: Sequence[str] | Sequence[Sequence[str]],
        *,
        max_ingredients: int = 34,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          vecs: [B, N, width]
          ingredient_pad_mask: [B, N] bool
        """
        if len(texts) == 0:
            vecs = torch.zeros((0, max_ingredients, self.width), device=self.device, dtype=torch.float32)
            mask = torch.ones((0, max_ingredients), device=self.device, dtype=torch.bool)
            return vecs, mask

        per_sample: List[List[str]] = []
        if isinstance(texts[0], str):  # type: ignore[index]
            for s in texts:  # type: ignore[assignment]
                per_sample.append(self._split(s))
        else:
            for lst in texts:  # type: ignore[assignment]
                per_sample.append([str(x).strip() for x in lst if str(x).strip()])

        # truncate
        per_sample = [xs[:max_ingredients] for xs in per_sample]

        bsz = len(per_sample)
        width = self.width
        out = torch.zeros((bsz, max_ingredients, width), device=self.device, dtype=torch.float32)
        pad_mask = torch.ones((bsz, max_ingredients), device=self.device, dtype=torch.bool)

        flat: List[str] = []
        owners: List[Tuple[int, int]] = []
        for b, xs in enumerate(per_sample):
            for i, ing in enumerate(xs):
                flat.append(ing)
                owners.append((b, i))
                pad_mask[b, i] = False

        if len(flat) == 0:
            return out, pad_mask

        tokens = self._tokenizer(flat)
        if not isinstance(tokens, torch.Tensor):
            tokens = torch.tensor(tokens, dtype=torch.long)
        tokens = tokens.to(self.device)

        vecs = self._encode_tokens(tokens).to(dtype=out.dtype)  # [Nflat, width]

        for row, (b, i) in enumerate(owners):
            out[b, i] = vecs[row]

        # keep padded slots strictly zero
        out = out.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        return out, pad_mask


class IngredientAttrMLP(nn.Module):
    def __init__(self, in_dim: int = 4, hidden_dim: int = 512, out_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(self.net(x))


class OpenCLIPIngredientPromptEncoder(nn.Module):
    """
    "Prompt-style" ingredient encoder (per-ingredient 77 tokens), with:
      - Learnable context tokens (like CoOp / your existing prompt encoder)
      - Ingredient attribute injection (e.g., per-gram nutrition from ingredients_metadata.csv)

    For each ingredient:
      [SOS] + [Learnable_Context] + [Attr_Embedding] + [Ingredient Tokens] + [EOS] + [PAD...]

    Output:
      - ingredient_vecs: [B, N, width] (EOT feature after ln_final; pre text_projection)
      - ingredient_pad_mask: [B, N] bool (True means PAD/ignore)
    """

    def __init__(
        self,
        token_embedding: nn.Embedding,
        positional_embedding: nn.Parameter,
        transformer: nn.Module,
        ln_final: nn.Module,
        context_length: int,
        *,
        tokenizer,
        transformer_width: int = 512,
        n_ctx: int = 8,
        attr_dim: int = 4,
        attr_min: Optional[torch.Tensor] = None,
        attr_max: Optional[torch.Tensor] = None,
        sos_token_id: int = 49406,
        eos_token_id: int = 49407,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self._base_frozen = False
        self.token_embedding = token_embedding
        self.positional_embedding = positional_embedding
        self.transformer = transformer
        self.ln_final = ln_final
        self.context_length = int(context_length)
        self.transformer_width = int(transformer_width)
        self.sos_token_id = int(sos_token_id)
        self.eos_token_id = int(eos_token_id)
        self.attn_mask = attn_mask
        self._tokenizer = tokenizer

        self.context = LearnableContext(n_ctx=n_ctx, width=self.transformer_width)
        self.attr_mlp = IngredientAttrMLP(in_dim=attr_dim, hidden_dim=self.transformer_width, out_dim=self.transformer_width)
        self.delta_pos = nn.Parameter(torch.zeros(self.context_length, self.transformer_width))

        if attr_min is not None:
            self.register_buffer("attr_min", attr_min.clone().float())
        else:
            self.attr_min = None
        if attr_max is not None:
            self.register_buffer("attr_max", attr_max.clone().float())
        else:
            self.attr_max = None

    @classmethod
    def from_open_clip(
        cls,
        clip_model: nn.Module,
        *,
        tokenizer,
        n_ctx: int = 8,
        attr_dim: int = 4,
        attr_min: Optional[torch.Tensor] = None,
        attr_max: Optional[torch.Tensor] = None,
        sos_token_id: int = 49406,
        eos_token_id: int = 49407,
    ) -> "OpenCLIPIngredientPromptEncoder":
        context_length = int(getattr(clip_model, "context_length"))
        token_embedding = getattr(clip_model, "token_embedding")
        transformer_width = int(getattr(token_embedding, "embedding_dim"))
        positional_embedding = getattr(clip_model, "positional_embedding")
        transformer = getattr(clip_model, "transformer")
        ln_final = getattr(clip_model, "ln_final")
        attn_mask = getattr(clip_model, "attn_mask", None)

        return cls(
            token_embedding=token_embedding,
            positional_embedding=positional_embedding,
            transformer=transformer,
            ln_final=ln_final,
            context_length=context_length,
            tokenizer=tokenizer,
            transformer_width=transformer_width,
            n_ctx=n_ctx,
            attr_dim=attr_dim,
            attr_min=attr_min,
            attr_max=attr_max,
            sos_token_id=sos_token_id,
            eos_token_id=eos_token_id,
            attn_mask=attn_mask,
        )

    @property
    def width(self) -> int:
        return self.transformer_width

    def freeze_base(self) -> None:
        for p in self.token_embedding.parameters():
            p.requires_grad = False
        for p in self.transformer.parameters():
            p.requires_grad = False
        for p in self.ln_final.parameters():
            p.requires_grad = False
        self._base_frozen = True

        try:
            self.transformer.eval()
        except Exception:
            pass
        try:
            self.ln_final.eval()
        except Exception:
            pass

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep the frozen CLIP text tower in eval mode (disables dropout) while allowing prompt params to train.
        if mode and getattr(self, "_base_frozen", False):
            try:
                self.transformer.eval()
            except Exception:
                pass
            try:
                self.ln_final.eval()
            except Exception:
                pass
        return self

    def set_attr_stats(self, attr_min: torch.Tensor, attr_max: torch.Tensor) -> None:
        self.register_buffer("attr_min", attr_min.clone().float())
        self.register_buffer("attr_max", attr_max.clone().float())

    def _normalize_attr(self, attrs: torch.Tensor) -> torch.Tensor:
        if self.attr_min is None or self.attr_max is None:
            return attrs
        denom = (self.attr_max - self.attr_min).clamp_min(1e-6)
        return (attrs - self.attr_min) / denom

    def _call_transformer(self, x: torch.Tensor) -> torch.Tensor:
        if self.attn_mask is None:
            return self.transformer(x)
        mask = self.attn_mask
        if isinstance(mask, torch.Tensor):
            mask = mask.to(device=x.device)
        try:
            return self.transformer(x, attn_mask=mask)
        except TypeError:
            try:
                return self.transformer(x, mask)
            except TypeError:
                return self.transformer(x)

    def _split_ingredients(self, text: str, delimiter: str = ",") -> List[str]:
        parts = [p.strip() for p in str(text).split(delimiter)]
        return [p for p in parts if p]

    def forward(
        self,
        texts: Sequence[str] | Sequence[Sequence[str]],
        *,
        ingredient_attrs: Optional[torch.Tensor] = None,  # [B, N, attr_dim]
        max_ingredients: int = 34,
        delimiter: str = ",",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = self.token_embedding.weight.device
        dtype = self.token_embedding.weight.dtype

        if isinstance(texts, Sequence) and len(texts) == 0:
            vecs = torch.zeros((0, max_ingredients, self.width), device=device, dtype=torch.float32)
            mask = torch.ones((0, max_ingredients), device=device, dtype=torch.bool)
            return vecs, mask

        # Normalize attrs (per ingredient). If not provided, use zeros.
        if ingredient_attrs is None:
            ingredient_attrs = torch.zeros((len(texts), max_ingredients, self.attr_mlp.net[0].in_features), device=device, dtype=torch.float32)
        else:
            ingredient_attrs = ingredient_attrs.to(device=device).float()
            if ingredient_attrs.dim() != 3:
                raise ValueError(f"ingredient_attrs must be a 3D tensor [B, N, attr_dim], got shape={tuple(ingredient_attrs.shape)}")
            if ingredient_attrs.size(0) != len(texts):
                raise ValueError(f"ingredient_attrs batch size mismatch: got B={ingredient_attrs.size(0)} but texts has len={len(texts)}")

        ingredient_attrs = self._normalize_attr(ingredient_attrs)

        # Build per-sample ingredient lists
        per_sample: List[List[str]] = []
        if isinstance(texts[0], str):  # type: ignore[index]
            for s in texts:  # type: ignore[assignment]
                per_sample.append(self._split_ingredients(s, delimiter=delimiter))
        else:
            for lst in texts:  # type: ignore[assignment]
                per_sample.append([str(x).strip() for x in lst if str(x).strip()])

        per_sample = [xs[:max_ingredients] for xs in per_sample]

        bsz = len(per_sample)
        out = torch.zeros((bsz, max_ingredients, self.width), device=device, dtype=torch.float32)
        pad_mask = torch.ones((bsz, max_ingredients), device=device, dtype=torch.bool)

        # Flatten ingredients across batch for efficiency
        flat: List[str] = []
        owners: List[Tuple[int, int]] = []
        flat_attrs: List[torch.Tensor] = []
        for b, xs in enumerate(per_sample):
            for i, ing in enumerate(xs):
                pad_mask[b, i] = False
                flat.append(ing)
                owners.append((b, i))
                flat_attrs.append(ingredient_attrs[b, i])

        if len(flat) == 0:
            return out, pad_mask

        # Tokenize each ingredient independently to context_length (typically 77)
        tokens = self._tokenizer(flat)
        if not isinstance(tokens, torch.Tensor):
            tokens = torch.tensor(tokens, dtype=torch.long)
        tokens = tokens.to(device)

        # Extract ingredient token ids between [SOS] and [EOS]
        # We'll embed only the inner tokens to make room for ctx + attrs.
        inner_ids: List[torch.Tensor] = []
        for row in tokens:
            eos_pos = (row == self.eos_token_id).nonzero(as_tuple=False)
            eos_idx = int(eos_pos[0].item()) if eos_pos.numel() > 0 else int(row.shape[0] - 1)
            start = 1
            end = max(start, eos_idx)
            inner_ids.append(row[start:end])

        sos_embed = self.token_embedding(torch.tensor([self.sos_token_id], device=device)).to(dtype=dtype)  # [1,w]
        eos_embed = self.token_embedding(torch.tensor([self.eos_token_id], device=device)).to(dtype=dtype)  # [1,w]
        pad_embed = self.token_embedding(torch.tensor([0], device=device)).to(dtype=dtype)  # [1,w]

        ctx = self.context(len(flat)).to(device=device, dtype=dtype)  # [Nflat, n_ctx, w]
        attr_embed = self.attr_mlp(torch.stack(flat_attrs, dim=0)).unsqueeze(1).to(dtype=dtype)  # [Nflat,1,w]

        fixed_len = 1 + ctx.size(1) + 1 + 1  # SOS + ctx + attr + EOS
        max_ing_len = self.context_length - fixed_len
        if max_ing_len < 0:
            raise ValueError("context_length too small for ingredient prompt tokens")

        seqs: List[torch.Tensor] = []
        eos_indices: List[int] = []
        for i, ids in enumerate(inner_ids):
            ids = ids[:max_ing_len]
            ing_embeds = self.token_embedding(ids).to(dtype=dtype) if ids.numel() > 0 else None

            parts = [sos_embed]
            parts.append(ctx[i])
            parts.append(attr_embed[i])
            if ing_embeds is not None:
                parts.append(ing_embeds)
            parts.append(eos_embed)

            seq = torch.cat(parts, dim=0)  # [L,w]
            if seq.size(0) > self.context_length:
                seq = seq[: self.context_length]
                seq[-1] = eos_embed
            eos_idx = seq.size(0) - 1

            if seq.size(0) < self.context_length:
                pad_len = self.context_length - seq.size(0)
                seq = torch.cat([seq, pad_embed.repeat(pad_len, 1)], dim=0)

            seqs.append(seq)
            eos_indices.append(eos_idx)

        x = torch.stack(seqs, dim=0)  # [Nflat, L, w]
        pos = self.positional_embedding[: self.context_length].to(dtype=dtype) + self.delta_pos.to(dtype=dtype)
        x = x + pos

        x = x.permute(1, 0, 2)  # [L, Nflat, w]
        x = self._call_transformer(x)
        x = x.permute(1, 0, 2)  # [Nflat, L, w]
        x = self.ln_final(x)

        eos_indices_t = torch.tensor(eos_indices, device=device)
        vecs = x[torch.arange(x.size(0), device=device), eos_indices_t]  # [Nflat, w] (pre-proj)

        for row, (b, i) in enumerate(owners):
            out[b, i] = vecs[row].to(dtype=out.dtype)

        out = out.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        return out, pad_mask
