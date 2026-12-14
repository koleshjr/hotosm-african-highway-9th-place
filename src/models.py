"""High-resolution multi-scale mosaic road extraction architectures.

All models take arbitrary-size RGB tensors (B, 3, H, W) in [0, 1] (multiples of 32/16)
and output 3 crisp native-resolution logits: (B, 3, H, W) = [mask_2m, ridge_gauss, corridor_4m].

Supported families:
1. dinov3_sat_uper:  facebook/dinov3-vitl16-pretrain-sat493m + Multi-Scale DPT/UPerNet + High-Res CNN Stem
2. dinov3_vhr_uper:  DINOv3-ViT-L/16 VHR-continued (kshitijrajsharma/dinov3) + same heavy decoder
3. dinov3_web_uper:  facebook/dinov3-vitl16-pretrain-lvd1689m + same heavy decoder
4. dinov3_cnxt_uper: facebook/dinov3-convnext-large-pretrain-lvd1689m + UPerNet + High-Res CNN Stem
5. timm_uper:<name>: Any timm hierarchical backbone (convnext_large_mlp, swin_large, eva02, hrnet_w48, etc.)
"""
import re
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvGNAct(nn.Module):
    def __init__(self, in_c, out_c, k=3, s=1, p=1, groups=1):
        super().__init__()
        gn_groups = min(32, out_c)
        while out_c % gn_groups != 0:
            gn_groups //= 2
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, s, p, groups=groups, bias=False),
            nn.GroupNorm(gn_groups, out_c),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = ConvGNAct(c, c, 3, 1, 1)
        gn_groups = min(32, c)
        while c % gn_groups != 0:
            gn_groups //= 2
        self.conv2 = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, bias=False),
            nn.GroupNorm(gn_groups, c),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.conv2(self.conv1(x)))


class PyramidPooling(nn.Module):
    def __init__(self, in_c, out_c, bins=(1, 2, 3, 6)):
        super().__init__()
        mid = out_c // 4
        self.stages = nn.ModuleList([
            nn.Sequential(nn.AdaptiveAvgPool2d(b), ConvGNAct(in_c, mid, 1, 1, 0))
            for b in bins
        ])
        self.fuse = ConvGNAct(in_c + mid * len(bins), out_c, 3, 1, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        outs = [x] + [F.interpolate(s(x), size=(h, w), mode="bilinear", align_corners=False) for s in self.stages]
        return self.fuse(torch.cat(outs, dim=1))


class HighResUPerHead(nn.Module):
    """UPerNet + FPN + Full-Resolution RGB Detail Branch -> crisp 1x output."""

    def __init__(self, in_channels, fpn_dim=256, out_channels=3):
        super().__init__()
        assert len(in_channels) == 4  # [1/4, 1/8, 1/16, 1/32]
        self.ppm = PyramidPooling(in_channels[3], fpn_dim)
        self.laterals = nn.ModuleList([
            ConvGNAct(in_channels[i], fpn_dim, 1, 1, 0) for i in range(3)
        ])
        self.fpn_convs = nn.ModuleList([
            ConvGNAct(fpn_dim, fpn_dim, 3, 1, 1) for _ in range(3)
        ])
        self.fpn_fuse = nn.Sequential(
            ConvGNAct(fpn_dim * 4, fpn_dim, 3, 1, 1),
            ResBlock(fpn_dim),
        )
        self.fpn_drop = nn.Dropout2d(0.10)

        # High-resolution RGB detail stem (preserves crisp 1-pixel road edges!)
        self.stem1 = nn.Sequential(ConvGNAct(3, 32, 3, 1, 1), ResBlock(32))           # 1x
        self.stem2 = nn.Sequential(ConvGNAct(32, 64, 3, 2, 1), ResBlock(64))          # 1/2x
        self.stem4 = nn.Sequential(ConvGNAct(64, 128, 3, 2, 1), ResBlock(128))        # 1/4x

        self.merge4 = nn.Sequential(ConvGNAct(fpn_dim + 128, 160, 3, 1, 1), ResBlock(160))
        self.merge2 = nn.Sequential(ConvGNAct(160 + 64, 96, 3, 1, 1), ResBlock(96))
        self.merge1 = nn.Sequential(ConvGNAct(96 + 32, 64, 3, 1, 1), ResBlock(64))
        self.head = nn.Conv2d(64, out_channels, 1)

    def forward(self, x_norm, feats):
        c2, c3, c4, c5 = feats  # 1/4, 1/8, 1/16, 1/32
        p5 = self.ppm(c5)
        p4 = self.laterals[2](c4) + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False)
        p3 = self.laterals[1](c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.laterals[0](c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)

        p4 = self.fpn_convs[2](p4)
        p3 = self.fpn_convs[1](p3)
        p2 = self.fpn_convs[0](p2)

        h4, w4 = p2.shape[-2:]
        fpn_cat = torch.cat([
            p2,
            F.interpolate(p3, size=(h4, w4), mode="bilinear", align_corners=False),
            F.interpolate(p4, size=(h4, w4), mode="bilinear", align_corners=False),
            F.interpolate(p5, size=(h4, w4), mode="bilinear", align_corners=False),
        ], dim=1)
        sem4 = self.fpn_drop(self.fpn_fuse(fpn_cat))

        s1 = self.stem1(x_norm)
        s2 = self.stem2(s1)
        s4 = self.stem4(s2)

        if sem4.shape[-2:] != s4.shape[-2:]:
            sem4 = F.interpolate(sem4, size=s4.shape[-2:], mode="bilinear", align_corners=False)
        d4 = self.merge4(torch.cat([sem4, s4], dim=1))
        d2 = self.merge2(torch.cat([F.interpolate(d4, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
        d1 = self.merge1(torch.cat([F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
        return self.head(d1)


class StripRoadContext(nn.Module):
    """D-LinkNet + Directional Strip-Conv context block tailored for thin, occluded linear roads."""

    def __init__(self, in_c, out_c):
        super().__init__()
        self.proj = ConvGNAct(in_c, out_c, 1, 1, 0)
        mid = out_c // 4
        gn_g = min(16, mid)
        while mid % gn_g != 0:
            gn_g //= 2
        # Anisotropic horizontal & vertical strip convolutions capture elongated roads across canopy gaps
        self.h_strip = nn.Sequential(
            nn.Conv2d(out_c, mid, kernel_size=(1, 11), padding=(0, 5), bias=False),
            nn.GroupNorm(gn_g, mid),
            nn.GELU(),
        )
        self.v_strip = nn.Sequential(
            nn.Conv2d(out_c, mid, kernel_size=(11, 1), padding=(5, 0), bias=False),
            nn.GroupNorm(gn_g, mid),
            nn.GELU(),
        )
        # Multi-scale atrous convolutions capture diagonal roads and intersection junctions
        self.d2 = nn.Sequential(
            nn.Conv2d(out_c, mid, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(gn_g, mid),
            nn.GELU(),
        )
        self.d4 = nn.Sequential(
            nn.Conv2d(out_c, mid, kernel_size=3, padding=4, dilation=4, bias=False),
            nn.GroupNorm(gn_g, mid),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            ConvGNAct(out_c + 4 * mid, out_c, 3, 1, 1),
            ResBlock(out_c),
        )

    def forward(self, x):
        p = self.proj(x)
        return self.fuse(torch.cat([p, self.h_strip(p), self.v_strip(p), self.d2(p), self.d4(p)], dim=1))


class HighResStripUNetHead(nn.Module):
    """Alternative decoder for true decoder diversity: Directional Strip-Context + Progressive UNet + RGB Stem."""

    def __init__(self, in_channels, dim=256, out_channels=3):
        super().__init__()
        assert len(in_channels) == 4  # [1/4, 1/8, 1/16, 1/32]
        self.ctx5 = StripRoadContext(in_channels[3], dim)
        self.ctx4 = StripRoadContext(in_channels[2], dim)
        self.lat3 = ConvGNAct(in_channels[1], dim // 2, 1, 1, 0)
        self.lat2 = ConvGNAct(in_channels[0], dim // 2, 1, 1, 0)

        self.up4 = nn.Sequential(ConvGNAct(dim * 2, dim, 3, 1, 1), ResBlock(dim))
        self.up3 = nn.Sequential(ConvGNAct(dim + dim // 2, dim // 2, 3, 1, 1), ResBlock(dim // 2))
        self.up2 = nn.Sequential(ConvGNAct(dim, dim // 2, 3, 1, 1), ResBlock(dim // 2))
        self.drop = nn.Dropout2d(0.10)

        # High-res RGB detail branch
        self.stem1 = nn.Sequential(ConvGNAct(3, 32, 3, 1, 1), ResBlock(32))
        self.stem2 = nn.Sequential(ConvGNAct(32, 64, 3, 2, 1), ResBlock(64))
        self.stem4 = nn.Sequential(ConvGNAct(64, 128, 3, 2, 1), ResBlock(128))

        self.merge4 = nn.Sequential(ConvGNAct(dim // 2 + 128, 160, 3, 1, 1), ResBlock(160))
        self.merge2 = nn.Sequential(ConvGNAct(160 + 64, 96, 3, 1, 1), ResBlock(96))
        self.merge1 = nn.Sequential(ConvGNAct(96 + 32, 64, 3, 1, 1), ResBlock(64))
        self.head = nn.Conv2d(64, out_channels, 1)

    def forward(self, x_norm, feats):
        c2, c3, c4, c5 = feats
        d5 = self.ctx5(c5)
        d4 = self.up4(torch.cat([self.ctx4(c4), F.interpolate(d5, size=c4.shape[-2:], mode="bilinear", align_corners=False)], dim=1))
        d3 = self.up3(torch.cat([self.lat3(c3), F.interpolate(d4, size=c3.shape[-2:], mode="bilinear", align_corners=False)], dim=1))
        sem4 = self.drop(self.up2(torch.cat([self.lat2(c2), F.interpolate(d3, size=c2.shape[-2:], mode="bilinear", align_corners=False)], dim=1)))

        s1 = self.stem1(x_norm)
        s2 = self.stem2(s1)
        s4 = self.stem4(s2)

        if sem4.shape[-2:] != s4.shape[-2:]:
            sem4 = F.interpolate(sem4, size=s4.shape[-2:], mode="bilinear", align_corners=False)
        m4 = self.merge4(torch.cat([sem4, s4], dim=1))
        m2 = self.merge2(torch.cat([F.interpolate(m4, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
        m1 = self.merge1(torch.cat([F.interpolate(m2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
        return self.head(m1)


class HighResUNetPPHead(nn.Module):
    """True Nested Dense Multi-Scale UNet++ Decoder + Directional Strip-Context + Full-Res RGB Skip Pyramid.

    Unlike single-pass UPer/UNet heads, UNet++ builds dense nested intermediate nodes X^{i,j} across
    ALL 6 scales (1/1, 1/2, 1/4, 1/8, 1/16, 1/32), bridging the semantic gap between high-res 1px
    edges (1m footpaths/alleys) and deep global road context before fusing multi-level outputs.
    """

    def __init__(self, in_channels, dim=256, out_channels=3):
        super().__init__()
        assert len(in_channels) == 4  # [1/4, 1/8, 1/16, 1/32]
        c0, c1, c2, c3, c4, c5 = 32, 64, 128, 160, 192, dim

        # Full-resolution RGB pyramid (1/1, 1/2)
        self.x0_0 = nn.Sequential(ConvGNAct(3, c0, 3, 1, 1), ResBlock(c0))
        self.x1_0 = nn.Sequential(ConvGNAct(c0, c1, 3, 2, 1), ResBlock(c1))

        # Encoder lateral projections (1/4, 1/8, 1/16, 1/32) with StripRoadContext at 1/16 & 1/32
        self.rgb2 = nn.Sequential(ConvGNAct(c1, c1, 3, 2, 1), ResBlock(c1))
        self.x2_0 = nn.Sequential(ConvGNAct(in_channels[0] + c1, c2, 3, 1, 1), ResBlock(c2))
        self.x3_0 = nn.Sequential(ConvGNAct(in_channels[1], c3, 1, 1, 0), ResBlock(c3))
        self.x4_0 = StripRoadContext(in_channels[2], c4)
        self.x5_0 = StripRoadContext(in_channels[3], c5)

        # Nested UNet++ column j=1
        self.x4_1 = nn.Sequential(ConvGNAct(c4 + c5, c4, 3, 1, 1), ResBlock(c4))
        self.x3_1 = nn.Sequential(ConvGNAct(c3 + c4, c3, 3, 1, 1), ResBlock(c3))
        self.x2_1 = nn.Sequential(ConvGNAct(c2 + c3, c2, 3, 1, 1), ResBlock(c2))
        self.x1_1 = nn.Sequential(ConvGNAct(c1 + c2, c1, 3, 1, 1), ResBlock(c1))
        self.x0_1 = nn.Sequential(ConvGNAct(c0 + c1, c0, 3, 1, 1), ResBlock(c0))

        # Nested UNet++ column j=2 (dense skip concatenation of j=0, j=1, and upsampled lower scale)
        self.x3_2 = nn.Sequential(ConvGNAct(c3 * 2 + c4, c3, 3, 1, 1), ResBlock(c3))
        self.x2_2 = nn.Sequential(ConvGNAct(c2 * 2 + c3, c2, 3, 1, 1), ResBlock(c2))
        self.x1_2 = nn.Sequential(ConvGNAct(c1 * 2 + c2, c1, 3, 1, 1), ResBlock(c1))
        self.x0_2 = nn.Sequential(ConvGNAct(c0 * 2 + c1, c0, 3, 1, 1), ResBlock(c0))

        # Nested UNet++ column j=3 (full semantic + crisp spatial fusion at 1/4, 1/2, 1/1)
        self.x2_3 = nn.Sequential(ConvGNAct(c2 * 3 + c3, c2, 3, 1, 1), StripRoadContext(c2, c2))
        self.x1_3 = nn.Sequential(ConvGNAct(c1 * 3 + c2, c1, 3, 1, 1), ResBlock(c1))
        self.x0_3 = nn.Sequential(ConvGNAct(c0 * 3 + c1, c0, 3, 1, 1), ResBlock(c0))

        # Final UNet++ multi-depth fusion at native 1/1 resolution (combines X^{0,1}, X^{0,2}, X^{0,3})
        self.drop = nn.Dropout2d(0.10)
        self.final_fuse = nn.Sequential(
            ConvGNAct(c0 * 3, 64, 3, 1, 1),
            ResBlock(64),
        )
        self.head = nn.Conv2d(64, out_channels, 1)

    @staticmethod
    def _up(x, ref):
        if x.shape[-2:] == ref.shape[-2:]:
            return x
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x_norm, feats):
        f2, f3, f4, f5 = feats  # 1/4, 1/8, 1/16, 1/32
        x0_0 = self.x0_0(x_norm)
        x1_0 = self.x1_0(x0_0)
        r2 = self.rgb2(x1_0)
        x2_0 = self.x2_0(torch.cat([self._up(f2, r2), r2], dim=1))
        x3_0 = self.x3_0(f3)
        x4_0 = self.x4_0(f4)
        x5_0 = self.x5_0(f5)

        # Column j=1
        x4_1 = self.x4_1(torch.cat([x4_0, self._up(x5_0, x4_0)], dim=1))
        x3_1 = self.x3_1(torch.cat([x3_0, self._up(x4_0, x3_0)], dim=1))
        x2_1 = self.x2_1(torch.cat([x2_0, self._up(x3_0, x2_0)], dim=1))
        x1_1 = self.x1_1(torch.cat([x1_0, self._up(x2_0, x1_0)], dim=1))
        x0_1 = self.x0_1(torch.cat([x0_0, self._up(x1_0, x0_0)], dim=1))

        # Column j=2
        x3_2 = self.x3_2(torch.cat([x3_0, x3_1, self._up(x4_1, x3_0)], dim=1))
        x2_2 = self.x2_2(torch.cat([x2_0, x2_1, self._up(x3_1, x2_0)], dim=1))
        x1_2 = self.x1_2(torch.cat([x1_0, x1_1, self._up(x2_1, x1_0)], dim=1))
        x0_2 = self.x0_2(torch.cat([x0_0, x0_1, self._up(x1_1, x0_0)], dim=1))

        # Column j=3
        x2_3 = self.drop(self.x2_3(torch.cat([x2_0, x2_1, x2_2, self._up(x3_2, x2_0)], dim=1)))
        x1_3 = self.x1_3(torch.cat([x1_0, x1_1, x1_2, self._up(x2_3, x1_0)], dim=1))
        x0_3 = self.x0_3(torch.cat([x0_0, x0_1, x0_2, self._up(x1_3, x0_0)], dim=1))

        fused = self.final_fuse(torch.cat([x0_1, x0_2, x0_3], dim=1))
        return self.head(fused)


def _make_decoder(decoder_type, in_channels, dim=256, out_channels=3):
    if decoder_type == "unetpp":
        return HighResUNetPPHead(in_channels, dim=dim, out_channels=out_channels)
    if decoder_type == "strip":
        return HighResStripUNetHead(in_channels, dim=dim, out_channels=out_channels)
    return HighResUPerHead(in_channels, fpn_dim=dim, out_channels=out_channels)


class DINOv3UPerRoad(nn.Module):
    """DINOv3 ViT-L/16, ViT-H+/16, or ViT-7B/16 with DPT-style multi-scale reassembly + UPer or StripUNet Head."""

    def __init__(self, model_id="facebook/dinov3-vitl16-pretrain-sat493m", vhr_weights_path=None,
                 mean=(0.430, 0.411, 0.296), std=(0.213, 0.156, 0.143), fpn_dim=256, out_channels=3, decoder_type="uper"):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(model_id)
        if vhr_weights_path is not None:
            self._load_vhr_weights(vhr_weights_path)

        cfg = self.encoder.config
        self.hidden_size = cfg.hidden_size
        self.patch_size = cfg.patch_size
        self.num_prefix = 1 + getattr(cfg, "num_register_tokens", 0)
        n_layers = cfg.num_hidden_layers
        self.tap_layers = (n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers)  # (6, 12, 18, 24) for ViT-L

        # DPT-style learned spatial reassembly from 1/16 token grid -> [1/4, 1/8, 1/16, 1/32]
        d = 256
        self.reassemble_4 = nn.Sequential(
            ConvGNAct(self.hidden_size, d, 1, 1, 0),
            nn.ConvTranspose2d(d, d, kernel_size=4, stride=4, bias=False),
            nn.GroupNorm(32, d), nn.GELU(),
        )
        self.reassemble_8 = nn.Sequential(
            ConvGNAct(self.hidden_size, d, 1, 1, 0),
            nn.ConvTranspose2d(d, d, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(32, d), nn.GELU(),
        )
        self.reassemble_16 = ConvGNAct(self.hidden_size, d, 1, 1, 0)
        self.reassemble_32 = nn.Sequential(
            ConvGNAct(self.hidden_size, d, 1, 1, 0),
            ConvGNAct(d, d, 3, 2, 1),
        )

        self.decoder = _make_decoder(decoder_type, [d, d, d, d], dim=fpn_dim, out_channels=out_channels)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def _load_vhr_weights(self, path):
        """Load VHR-continued DINOv3 weights cleanly into HF DINOv3ViTModel."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            for k in ("teacher", "student", "model", "state_dict"):
                if k in ckpt and isinstance(ckpt[k], dict):
                    ckpt = ckpt[k]
                    break
        # Strip common prefixes like backbone., module., encoder.
        cleaned = {}
        for k, v in ckpt.items():
            nk = k
            for pref in ("module.", "backbone.", "encoder."):
                if nk.startswith(pref):
                    nk = nk[len(pref):]
            cleaned[nk] = v
        # Attempt direct load first; if dinov3 repo naming (blocks.i.*), map to HF naming
        hf_keys = set(self.encoder.state_dict().keys())
        if len(hf_keys & set(cleaned.keys())) < 50:
            mapped = self._map_official_dinov3_to_hf(cleaned)
            missing, unexpected = self.encoder.load_state_dict(mapped, strict=False)
        else:
            missing, unexpected = self.encoder.load_state_dict(cleaned, strict=False)
        print(f"[VHR load] loaded from {path}: missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
        if missing:
            print("  sample missing:", missing[:10], flush=True)
        if unexpected:
            print("  sample unexpected:", unexpected[:10], flush=True)

    def _map_official_dinov3_to_hf(self, sd):
        """Map Meta/timm DINOv3 keys (patch_embed, blocks.i.*) -> HF transformers DINOv3ViTModel keys."""
        hf_keys = set(self.encoder.state_dict().keys())
        layer_prefix = "model.layer" if any(k.startswith("model.layer.") for k in hf_keys) else "layer"
        out = {}
        for k, v in sd.items():
            if k == "cls_token":
                out["embeddings.cls_token"] = v
            elif k in ("storage_tokens", "reg_token"):
                out["embeddings.register_tokens"] = v
            elif k == "mask_token":
                out["embeddings.mask_token"] = v
            elif k == "patch_embed.proj.weight":
                out["embeddings.patch_embeddings.weight"] = v
            elif k == "patch_embed.proj.bias":
                out["embeddings.patch_embeddings.bias"] = v
            elif k == "norm.weight":
                out["norm.weight"] = v
            elif k == "norm.bias":
                out["norm.bias"] = v
            elif k.startswith("blocks."):
                parts = k.split(".")
                idx = parts[1]
                rest = ".".join(parts[2:])
                pfx = f"{layer_prefix}.{idx}"
                if rest == "norm1.weight": out[f"{pfx}.norm1.weight"] = v
                elif rest == "norm1.bias": out[f"{pfx}.norm1.bias"] = v
                elif rest == "norm2.weight": out[f"{pfx}.norm2.weight"] = v
                elif rest == "norm2.bias": out[f"{pfx}.norm2.bias"] = v
                elif rest in ("ls1.gamma", "gamma_1"): out[f"{pfx}.layer_scale1.lambda1"] = v
                elif rest in ("ls2.gamma", "gamma_2"): out[f"{pfx}.layer_scale2.lambda1"] = v
                elif rest == "attn.qkv.weight":
                    q, kk, vv = v.chunk(3, dim=0)
                    out[f"{pfx}.attention.q_proj.weight"] = q
                    out[f"{pfx}.attention.k_proj.weight"] = kk
                    out[f"{pfx}.attention.v_proj.weight"] = vv
                elif rest == "attn.qkv.bias":
                    q, kk, vv = v.chunk(3, dim=0)
                    out[f"{pfx}.attention.q_proj.bias"] = q
                    out[f"{pfx}.attention.k_proj.bias"] = kk
                    out[f"{pfx}.attention.v_proj.bias"] = vv
                elif rest == "attn.proj.weight": out[f"{pfx}.attention.o_proj.weight"] = v
                elif rest == "attn.proj.bias": out[f"{pfx}.attention.o_proj.bias"] = v
                elif rest == "mlp.fc1.weight": out[f"{pfx}.mlp.up_proj.weight"] = v
                elif rest == "mlp.fc1.bias": out[f"{pfx}.mlp.up_proj.bias"] = v
                elif rest == "mlp.fc2.weight": out[f"{pfx}.mlp.down_proj.weight"] = v
                elif rest == "mlp.fc2.bias": out[f"{pfx}.mlp.down_proj.bias"] = v
        # If qkv had no bias (timm dinov3 uses qkv_bias=False), zero out HF q/v biases if present
        for k in hf_keys:
            if k not in out and (k.endswith(".attention.q_proj.bias") or k.endswith(".attention.v_proj.bias")):
                out[k] = torch.zeros_like(self.encoder.state_dict()[k])
        return out

    def forward(self, image):
        x = (image - self.mean) / self.std
        B, _, H, W = x.shape
        gh, gw = H // self.patch_size, W // self.patch_size
        hidden = self.encoder(pixel_values=x, output_hidden_states=True).hidden_states
        taps = []
        for idx in self.tap_layers:
            tok = hidden[idx][:, self.num_prefix:, :]
            taps.append(tok.transpose(1, 2).reshape(B, self.hidden_size, gh, gw))
        c2 = self.reassemble_4(taps[0])
        c3 = self.reassemble_8(taps[1])
        c4 = self.reassemble_16(taps[2])
        c5 = self.reassemble_32(taps[3])
        return self.decoder(x, (c2, c3, c4, c5))


class HFConvNeXtUPerRoad(nn.Module):
    """DINOv3 ConvNeXt-Large (distilled from DINOv3-7B!) + HighRes UPerHead."""

    def __init__(self, model_id="facebook/dinov3-convnext-large-pretrain-lvd1689m",
                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), fpn_dim=256, out_channels=3):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(model_id)
        # Discover stage channels cleanly with a tiny dummy pass
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 128, 128)
            hs = self.encoder(pixel_values=dummy, output_hidden_states=True).hidden_states
            # Take the last 4 spatial feature maps at 1/4, 1/8, 1/16, 1/32
            spatial = [h for h in hs if h.ndim == 4]
            self.stage_indices = list(range(len(spatial) - 4, len(spatial)))
            ch = [spatial[i].shape[1] for i in self.stage_indices]
        self.decoder = HighResUPerHead(ch, fpn_dim=fpn_dim, out_channels=out_channels)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, image):
        x = (image - self.mean) / self.std
        hs = self.encoder(pixel_values=x, output_hidden_states=True).hidden_states
        spatial = [h for h in hs if h.ndim == 4]
        feats = [spatial[i] for i in self.stage_indices]
        return self.decoder(x, feats)


class TimmUPerRoad(nn.Module):
    """Any timm 4-stage hierarchical backbone (MaxViT, SAM2-Hiera, SwinV2, ConvNeXtV2, HRNet) + UPer or StripUNet Head."""

    def __init__(self, timm_name="convnextv2_large.fcmae_ft_in22k_in1k_384",
                 fpn_dim=256, out_channels=3, img_size=None, decoder_type="uper", grad_ckpt=False):
        super().__init__()
        import timm
        kwargs = dict(pretrained=True, features_only=True)
        needs_img_size = any(k in timm_name for k in ("swin", "eva", "maxvit", "coat", "pvt"))
        if img_size is not None and needs_img_size:
            kwargs["img_size"] = img_size
        self.encoder = timm.create_model(timm_name, **kwargs)
        if grad_ckpt and hasattr(self.encoder, "set_grad_checkpointing"):
            self.encoder.set_grad_checkpointing(True)
        self.stage_channels = list(self.encoder.feature_info.channels()[-4:])
        self.n_feats = len(self.encoder.feature_info.channels())
        cfg = self.encoder.default_cfg
        mean = cfg.get("mean", (0.485, 0.456, 0.406))
        std = cfg.get("std", (0.229, 0.224, 0.225))
        self.decoder = _make_decoder(decoder_type, self.stage_channels, dim=fpn_dim, out_channels=out_channels)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, image):
        x = (image - self.mean) / self.std
        feats = self.encoder(x)[-4:]
        fixed = []
        for f, expected_c in zip(feats, self.stage_channels):
            if f.ndim == 4 and f.shape[1] != expected_c and f.shape[-1] == expected_c:
                f = f.permute(0, 3, 1, 2).contiguous()
            fixed.append(f)
        return self.decoder(x, fixed)


class DINOv2UPerRoad(nn.Module):
    """DINOv2 with Registers (Large 304M / Giant 1.14B, patch-14, LVD-142M) + DPT reassembly + UPer or Strip Head."""

    def __init__(self, model_id="facebook/dinov2-with-registers-large",
                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
                 fpn_dim=256, out_channels=3, decoder_type="uper", grad_ckpt=False):
        super().__init__()
        import inspect
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(model_id)
        if grad_ckpt and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()
        self._accepts_interp = "interpolate_pos_encoding" in inspect.signature(self.encoder.forward).parameters

        cfg = self.encoder.config
        self.hidden_size = cfg.hidden_size
        self.patch_size = cfg.patch_size
        self.num_prefix = 1 + getattr(cfg, "num_register_tokens", 0)
        n_layers = cfg.num_hidden_layers
        self.tap_layers = (n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers)

        d = 256
        self.reassemble_4 = nn.Sequential(
            ConvGNAct(self.hidden_size, d, 1, 1, 0),
            nn.ConvTranspose2d(d, d, kernel_size=4, stride=4, bias=False),
            nn.GroupNorm(32, d), nn.GELU(),
        )
        self.reassemble_8 = nn.Sequential(
            ConvGNAct(self.hidden_size, d, 1, 1, 0),
            nn.ConvTranspose2d(d, d, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(32, d), nn.GELU(),
        )
        self.reassemble_16 = ConvGNAct(self.hidden_size, d, 1, 1, 0)
        self.reassemble_32 = nn.Sequential(
            ConvGNAct(self.hidden_size, d, 1, 1, 0),
            ConvGNAct(d, d, 3, 2, 1),
        )
        self.decoder = _make_decoder(decoder_type, [d, d, d, d], dim=fpn_dim, out_channels=out_channels)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, image):
        x = (image - self.mean) / self.std
        B, _, H, W = x.shape
        gh, gw = H // self.patch_size, W // self.patch_size
        kw = dict(pixel_values=x, output_hidden_states=True)
        if self._accepts_interp:
            kw["interpolate_pos_encoding"] = True
        hidden = self.encoder(**kw).hidden_states
        taps = []
        for idx in self.tap_layers:
            tok = hidden[idx][:, self.num_prefix:, :]
            taps.append(tok.transpose(1, 2).reshape(B, self.hidden_size, gh, gw))
        c2 = self.reassemble_4(taps[0])
        c3 = self.reassemble_8(taps[1])
        c4 = self.reassemble_16(taps[2])
        c5 = self.reassemble_32(taps[3])
        return self.decoder(x, (c2, c3, c4, c5))


class SegFormerRoad(nn.Module):
    """SegFormer MiT-B5 (overlapping patch merging, Cityscapes-1024 pretrained) + StripUNet or UPer Head."""

    def __init__(self, model_id="nvidia/segformer-b5-finetuned-cityscapes-1024-1024",
                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
                 fpn_dim=256, out_channels=3, decoder_type="strip"):
        super().__init__()
        from transformers import SegformerModel
        self.encoder = SegformerModel.from_pretrained(model_id)
        ch = list(self.encoder.config.hidden_sizes)  # [64, 128, 320, 512]
        self.decoder = _make_decoder(decoder_type, ch, dim=fpn_dim, out_channels=out_channels)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, image):
        x = (image - self.mean) / self.std
        feats = list(self.encoder(pixel_values=x, output_hidden_states=True).hidden_states[-4:])
        return self.decoder(x, feats)


class EVA02Road(nn.Module):
    """EVA-02-Large (MIM-38M, patch-14, SwiGLU + 2D RoPE) via timm forward_intermediates + DPT reassembly."""

    def __init__(self, timm_name="eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
                 img_size=784, fpn_dim=256, out_channels=3, decoder_type="strip", grad_ckpt=False):
        super().__init__()
        import timm
        self.encoder = timm.create_model(timm_name, pretrained=True, img_size=img_size, num_classes=0)
        if grad_ckpt and hasattr(self.encoder, "set_grad_checkpointing"):
            self.encoder.set_grad_checkpointing(True)
        self.hidden_size = self.encoder.embed_dim
        n_layers = len(self.encoder.blocks)
        self.tap_indices = [n_layers // 4 - 1, n_layers // 2 - 1, (3 * n_layers) // 4 - 1, n_layers - 1]
        cfg = self.encoder.default_cfg
        mean = cfg.get("mean", (0.48145466, 0.4578275, 0.40821073))
        std = cfg.get("std", (0.26862954, 0.26130258, 0.27577711))

        d = 256
        self.reassemble_4 = nn.Sequential(
            ConvGNAct(self.hidden_size, d, 1, 1, 0),
            nn.ConvTranspose2d(d, d, kernel_size=4, stride=4, bias=False),
            nn.GroupNorm(32, d), nn.GELU(),
        )
        self.reassemble_8 = nn.Sequential(
            ConvGNAct(self.hidden_size, d, 1, 1, 0),
            nn.ConvTranspose2d(d, d, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(32, d), nn.GELU(),
        )
        self.reassemble_16 = ConvGNAct(self.hidden_size, d, 1, 1, 0)
        self.reassemble_32 = nn.Sequential(
            ConvGNAct(self.hidden_size, d, 1, 1, 0),
            ConvGNAct(d, d, 3, 2, 1),
        )
        self.decoder = _make_decoder(decoder_type, [d, d, d, d], dim=fpn_dim, out_channels=out_channels)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, image):
        x = (image - self.mean) / self.std
        taps = self.encoder.forward_intermediates(x, indices=self.tap_indices, intermediates_only=True, output_fmt="NCHW")
        c2 = self.reassemble_4(taps[0])
        c3 = self.reassemble_8(taps[1])
        c4 = self.reassemble_16(taps[2])
        c5 = self.reassemble_32(taps[3])
        return self.decoder(x, (c2, c3, c4, c5))


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / rank
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=5 ** 0.5)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.scale * self.up(self.down(x))


class DINOv3LoRAUPerRoad(DINOv3UPerRoad):
    """DINOv3-ViT-7B-SAT493M (or ViT-H+) with frozen bf16 backbone + LoRA + gradient checkpointing."""

    def __init__(self, model_id="facebook/dinov3-vit7b16-pretrain-sat493m", lora_rank=16,
                 mean=(0.430, 0.411, 0.296), std=(0.213, 0.156, 0.143), fpn_dim=256, out_channels=3, decoder_type="uper",
                 all_linear=False):
        super().__init__(model_id=model_id, mean=mean, std=std, fpn_dim=fpn_dim, out_channels=out_channels, decoder_type=decoder_type)
        self.encoder.requires_grad_(False)
        if hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()
        target_names = ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj") if all_linear else ("q_proj", "v_proj", "o_proj")
        targets = [n for n, m in self.encoder.named_modules()
                   if isinstance(m, nn.Linear) and n.split(".")[-1] in target_names]
        for n in targets:
            parent, attr = n.rsplit(".", 1)
            mod = self.encoder.get_submodule(parent)
            setattr(mod, attr, LoRALinear(getattr(mod, attr), rank=lora_rank, alpha=2.0 * lora_rank))
        # Keep frozen 7B base in bf16 to fit comfortably in 102GB VRAM; keep trainable LoRA weights in fp32
        self.encoder.to(dtype=torch.bfloat16)
        for p in self.encoder.parameters():
            if p.requires_grad:
                p.data = p.data.float()


def build_model(arch, img_size=768, vhr_weights_path=None, out_channels=3):
    if arch == "dinov3_sat_uper":
        return DINOv3UPerRoad("facebook/dinov3-vitl16-pretrain-sat493m",
                             mean=(0.430, 0.411, 0.296), std=(0.213, 0.156, 0.143), out_channels=out_channels)
    if arch == "dinov3_web_uper":
        return DINOv3UPerRoad("facebook/dinov3-vitl16-pretrain-lvd1689m",
                             mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), out_channels=out_channels)
    if arch == "dinov3_vhr_uper":
        return DINOv3UPerRoad("facebook/dinov3-vitl16-pretrain-lvd1689m",
                             vhr_weights_path=vhr_weights_path,
                             mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), out_channels=out_channels)
    if arch == "dinov3_vith_uper":
        return DINOv3UPerRoad("facebook/dinov3-vith16plus-pretrain-lvd1689m",
                             mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), out_channels=out_channels)
    if arch == "dinov3_sat7b_lora_uper":
        return DINOv3LoRAUPerRoad("facebook/dinov3-vit7b16-pretrain-sat493m", lora_rank=16,
                                 mean=(0.430, 0.411, 0.296), std=(0.213, 0.156, 0.143), out_channels=out_channels)
    if arch == "dinov3_sat_strip":
        return DINOv3UPerRoad("facebook/dinov3-vitl16-pretrain-sat493m",
                             mean=(0.430, 0.411, 0.296), std=(0.213, 0.156, 0.143), decoder_type="strip", out_channels=out_channels)
    if arch == "dinov3_vith_strip":
        return DINOv3UPerRoad("facebook/dinov3-vith16plus-pretrain-lvd1689m",
                             mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), decoder_type="strip", out_channels=out_channels)
    if arch == "dinov3_sat7b_lora_strip":
        return DINOv3LoRAUPerRoad("facebook/dinov3-vit7b16-pretrain-sat493m", lora_rank=32,
                                 mean=(0.430, 0.411, 0.296), std=(0.213, 0.156, 0.143), decoder_type="strip", out_channels=out_channels)
    if arch == "dinov3_sat7b_lora_unetpp":
        return DINOv3LoRAUPerRoad("facebook/dinov3-vit7b16-pretrain-sat493m", lora_rank=32,
                                 mean=(0.430, 0.411, 0.296), std=(0.213, 0.156, 0.143), decoder_type="unetpp", out_channels=out_channels)
    if arch == "dinov3_sat7b_lora64_unetpp":
        return DINOv3LoRAUPerRoad("facebook/dinov3-vit7b16-pretrain-sat493m", lora_rank=64, all_linear=True,
                                 mean=(0.430, 0.411, 0.296), std=(0.213, 0.156, 0.143), decoder_type="unetpp", out_channels=out_channels)
    if arch == "dinov3_cnxt_uper":
        return HFConvNeXtUPerRoad("facebook/dinov3-convnext-large-pretrain-lvd1689m", out_channels=out_channels)
    # --- Truly orthogonal NON-DINOv3 architectures ---
    if arch == "maxvit_large_strip":
        return TimmUPerRoad("maxvit_large_tf_512.in21k_ft_in1k", img_size=img_size, decoder_type="strip", out_channels=out_channels)
    if arch == "maxvit_large_uper":
        return TimmUPerRoad("maxvit_large_tf_512.in21k_ft_in1k", img_size=img_size, decoder_type="uper", out_channels=out_channels)
    if arch == "maxvit_xl_strip":
        return TimmUPerRoad("maxvit_xlarge_tf_512.in21k_ft_in1k", img_size=img_size, decoder_type="strip", grad_ckpt=True, out_channels=out_channels)
    if arch == "sam2_hiera_large_strip":
        return TimmUPerRoad("sam2_hiera_large.fb_r1024_2pt1", img_size=img_size, decoder_type="strip", out_channels=out_channels)
    if arch == "sam2_hiera_large_unetpp":
        return TimmUPerRoad("sam2_hiera_large.fb_r1024_2pt1", img_size=img_size, decoder_type="unetpp", out_channels=out_channels)
    if arch == "sam2_hiera_large_uper":
        return TimmUPerRoad("sam2_hiera_large.fb_r1024_2pt1", img_size=img_size, decoder_type="uper", out_channels=out_channels)
    if arch == "dinov2_large_strip":
        return DINOv2UPerRoad("facebook/dinov2-with-registers-large", decoder_type="strip", out_channels=out_channels)
    if arch == "dinov2_large_uper":
        return DINOv2UPerRoad("facebook/dinov2-with-registers-large", decoder_type="uper", out_channels=out_channels)
    if arch == "dinov2_giant_strip":
        return DINOv2UPerRoad("facebook/dinov2-with-registers-giant", decoder_type="strip", grad_ckpt=True, out_channels=out_channels)
    if arch == "dinov2_giant_unetpp":
        return DINOv2UPerRoad("facebook/dinov2-with-registers-giant", decoder_type="unetpp", grad_ckpt=True, out_channels=out_channels)
    if arch == "dinov2_giant_uper":
        return DINOv2UPerRoad("facebook/dinov2-with-registers-giant", decoder_type="uper", grad_ckpt=True, out_channels=out_channels)
    if arch == "swinv2_large_strip":
        return TimmUPerRoad("swinv2_large_window12to24_192to384.ms_in22k_ft_in1k", img_size=img_size, decoder_type="strip", out_channels=out_channels)
    if arch == "swinv2_large_unetpp":
        return TimmUPerRoad("swinv2_large_window12to24_192to384.ms_in22k_ft_in1k", img_size=img_size, decoder_type="unetpp", out_channels=out_channels)
    if arch == "swinv2_large_uper":
        return TimmUPerRoad("swinv2_large_window12to24_192to384.ms_in22k_ft_in1k", img_size=img_size, decoder_type="uper", out_channels=out_channels)
    if arch == "swin_large_strip":
        return TimmUPerRoad("swin_large_patch4_window12_384.ms_in22k_ft_in1k", img_size=img_size, decoder_type="strip", out_channels=out_channels)
    if arch == "swin_large_unetpp":
        return TimmUPerRoad("swin_large_patch4_window12_384.ms_in22k_ft_in1k", img_size=img_size, decoder_type="unetpp", out_channels=out_channels)
    if arch == "segformer_b5_strip":
        return SegFormerRoad("nvidia/segformer-b5-finetuned-cityscapes-1024-1024", decoder_type="strip", out_channels=out_channels)
    if arch == "segformer_b5_unetpp":
        return SegFormerRoad("nvidia/segformer-b5-finetuned-cityscapes-1024-1024", decoder_type="unetpp", out_channels=out_channels)
    if arch == "eva02_large_strip":
        return EVA02Road("eva02_large_patch14_448.mim_m38m_ft_in22k_in1k", img_size=img_size, decoder_type="strip", grad_ckpt=True, out_channels=out_channels)
    if arch == "eva02_large_unetpp":
        return EVA02Road("eva02_large_patch14_448.mim_m38m_ft_in22k_in1k", img_size=img_size, decoder_type="unetpp", grad_ckpt=True, out_channels=out_channels)
    if arch == "convnextv2_huge_strip":
        return TimmUPerRoad("convnextv2_huge.fcmae_ft_in22k_in1k_512", img_size=None, decoder_type="strip", grad_ckpt=True, out_channels=out_channels)
    if arch == "convnextv2_huge_unetpp":
        return TimmUPerRoad("convnextv2_huge.fcmae_ft_in22k_in1k_512", img_size=None, decoder_type="unetpp", grad_ckpt=True, out_channels=out_channels)
    if arch.startswith("timm_unetpp:"):
        return TimmUPerRoad(arch[12:], img_size=img_size, decoder_type="unetpp", out_channels=out_channels)
    if arch.startswith("timm_strip:"):
        return TimmUPerRoad(arch[11:], img_size=img_size, decoder_type="strip", out_channels=out_channels)
    if arch.startswith("timm:"):
        return TimmUPerRoad(arch[5:], img_size=img_size, decoder_type="uper", out_channels=out_channels)
    raise ValueError(f"Unknown arch: {arch}")


def build_param_groups(model, head_lr=3e-4, backbone_lr=4e-5, layer_decay=0.90, weight_decay=0.01):
    """Depth-normalized layer-wise LR decay for ViT/DINOv2/DINOv3/EVA02/Hiera/MaxViT/Swin/SegFormer/ConvNeXt.

    Key fix: check hierarchical stage patterns (stages_N / layers_N / block.N) BEFORE flat blocks.N
    so MaxViT/SwinV2 stage-3 blocks never get down-weighted as depth=0, and normalize depth [0..1]
    so deep 40-layer DINOv2-Giant / 48-block SAM2-Hiera models stay trainable (~0.15x..1.0x backbone_lr)
    instead of decaying to 1e-7!
    """
    enc_names = [n for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder.")]
    has_stages = any(re.search(r"encoder\.(?:encoder\.)?(?:stages|layers|block)[._](\d+)\.", n) for n in enc_names)
    max_stage = max(
        [int(m.group(1)) for n in enc_names if (m := re.search(r"encoder\.(?:encoder\.)?(?:stages|layers|block)[._](\d+)\.", n))],
        default=3,
    )
    max_vit = max(
        [int(m.group(1)) for n in enc_names if (m := re.search(r"(?:layer|blocks)\.(\d+)\.", n))],
        default=0,
    )
    # Depth-normalized floor multiplier (~0.15 for 24-48L models, ~0.25 for 4-stage models)
    min_vit_mult = max(0.12, layer_decay ** min(18, max(1, max_vit)))
    min_stage_mult = 0.25

    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        no_decay = (
            (param.ndim <= 1)
            or name.endswith(".bias")
            or ("norm" in name.lower())
            or ("gamma" in name.lower())
            or ("lambda1" in name.lower())
            or ("pos_embed" in name.lower())
            or ("relative_position" in name.lower())
        )
        wd = 0.0 if no_decay else weight_decay

        if not name.startswith("encoder."):
            lr = head_lr
            tag = f"head_wd{wd}"
        elif ".down." in name or ".up." in name:
            lr = head_lr * 0.5
            tag = f"lora_wd{wd}"
        else:
            m_stage = re.search(r"encoder\.(?:encoder\.)?(?:stages|layers|block)[._](\d+)\.", name) if has_stages else None
            m_vit = re.search(r"(?:layer|blocks)\.(\d+)\.", name) if (not has_stages and max_vit >= 6) else None
            if m_stage:
                st = int(m_stage.group(1))
                frac = st / max(1, max_stage)
                lr = backbone_lr * (min_stage_mult ** (1.0 - frac))
                tag = f"st{st}_wd{wd}"
            elif m_vit:
                depth = int(m_vit.group(1))
                frac = depth / max(1, max_vit)
                lr = backbone_lr * (min_vit_mult ** (1.0 - frac))
                tag = f"vit{depth}_wd{wd}"
            elif "embed" in name or "stem" in name or "patch" in name:
                lr = backbone_lr * (min_stage_mult if has_stages else min_vit_mult)
                tag = f"emb_wd{wd}"
            else:
                lr = backbone_lr
                tag = f"enc_top_wd{wd}"

        if tag not in groups:
            groups[tag] = {"params": [], "lr": lr, "peak_lr": lr, "weight_decay": wd}
        groups[tag]["params"].append(param)
    return list(groups.values())
