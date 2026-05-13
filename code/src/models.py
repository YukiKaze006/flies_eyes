"""
Dual-Head U-Net++ for fruit fly compound eye and orbit segmentation.
Supports variants: attention gates, SE blocks, residual blocks, deep supervision.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════
#  Basic building blocks
# ═══════════════════════════════════════════

class ConvBlock(nn.Module):
    """Double conv: Conv2d -> GroupNorm -> LeakyReLU repeated twice."""

    def __init__(self, in_ch, out_ch, groups=4):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ResConvBlock(nn.Module):
    """Residual double-conv block with projection shortcut if channels differ."""

    def __init__(self, in_ch, out_ch, groups=4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        return self.act(self.conv(x) + self.skip(x))


class SELayer(nn.Module):
    """Squeeze-and-Excitation channel attention (minimal overhead)."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.se(x)


class AttentionGate(nn.Module):
    """Attention gate for skip connections (Attention U-Net style).
    Gates encoder skip features using decoder gating signal."""

    def __init__(self, F_g, F_l, F_int=None):
        super().__init__()
        if F_int is None:
            F_int = F_l // 2
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, 1, bias=False),
            nn.GroupNorm(min(4, F_int), F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, 1, bias=False),
            nn.GroupNorm(min(4, F_int), F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        alpha = self.psi(F.relu(g1 + x1, inplace=True))
        return x * alpha


# ═══════════════════════════════════════════
#  Encoder (shared across all variants)
# ═══════════════════════════════════════════

class UNetPP_Encoder(nn.Module):
    """4-stage encoder with configurable channel widths."""

    def __init__(self, in_ch=3, nb=None, block_type="conv", se_reduction=4):
        super().__init__()
        if nb is None:
            nb = [8, 16, 32, 64]
        self.nb = nb
        self.pool = nn.MaxPool2d(2)

        Block = ResConvBlock if block_type == "residual" else ConvBlock

        self.conv0_0 = Block(in_ch, nb[0])
        self.conv1_0 = Block(nb[0], nb[1])
        self.conv2_0 = Block(nb[1], nb[2])
        self.conv3_0 = Block(nb[2], nb[3])

        self.se = block_type == "se"
        if self.se:
            self.se0 = SELayer(nb[0], se_reduction)
            self.se1 = SELayer(nb[1], se_reduction)
            self.se2 = SELayer(nb[2], se_reduction)
            self.se3 = SELayer(nb[3], se_reduction)

    def forward(self, x):
        x0 = self.conv0_0(x)
        x1 = self.conv1_0(self.pool(x0))
        x2 = self.conv2_0(self.pool(x1))
        x3 = self.conv3_0(self.pool(x2))
        if self.se:
            x0 = self.se0(x0)
            x1 = self.se1(x1)
            x2 = self.se2(x2)
            x3 = self.se3(x3)
        return x0, x1, x2, x3


# ═══════════════════════════════════════════
#  Decoders
# ═══════════════════════════════════════════

def _make_block(in_ch, out_ch, block_type):
    if block_type == "residual":
        return ResConvBlock(in_ch, out_ch)
    return ConvBlock(in_ch, out_ch)


class UNetPP_Decoder(nn.Module):
    """UNet++ style decoder with nested dense skip connections.

    Configurable with: block_type ("conv"|"residual"|"se"), dropout, se_reduction.
    """

    def __init__(self, num_classes=2, nb=None, block_type="conv",
                 dropout=0.0, se_reduction=4):
        super().__init__()
        if nb is None:
            nb = [8, 16, 32, 64]
        self.nb = nb
        self.block_type = block_type
        self.use_se = (block_type == "se")
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None

        self.up3_0 = nn.ConvTranspose2d(nb[3], nb[2], 2, 2)
        self.up2_0 = nn.ConvTranspose2d(nb[2], nb[1], 2, 2)
        self.up1_0 = nn.ConvTranspose2d(nb[1], nb[0], 2, 2)

        self.up2_1 = nn.ConvTranspose2d(nb[2], nb[1], 2, 2)
        self.up1_1 = nn.ConvTranspose2d(nb[1], nb[0], 2, 2)
        self.up1_2 = nn.ConvTranspose2d(nb[1], nb[0], 2, 2)

        self.conv2_1 = _make_block(nb[2] * 2, nb[2], block_type)
        self.conv1_1 = _make_block(nb[1] * 2, nb[1], block_type)
        self.conv0_1 = _make_block(nb[0] * 2, nb[0], block_type)
        self.conv1_2 = _make_block(nb[1] * 3, nb[1], block_type)
        self.conv0_2 = _make_block(nb[0] * 3, nb[0], block_type)
        self.conv0_3 = _make_block(nb[0] * 4, nb[0], block_type)

        self.final = nn.Conv2d(nb[0], num_classes, 1)

        if self.use_se:
            self.se2_1 = SELayer(nb[2], se_reduction)
            self.se1_1 = SELayer(nb[1], se_reduction)
            self.se0_1 = SELayer(nb[0], se_reduction)
            self.se1_2 = SELayer(nb[1], se_reduction)
            self.se0_2 = SELayer(nb[0], se_reduction)
            self.se0_3 = SELayer(nb[0], se_reduction)

    def _drop(self, x):
        if self.dropout is not None:
            x = self.dropout(x)
        return x

    def forward(self, x0, x1, x2, x3):
        x2_1 = self.conv2_1(torch.cat([x2, self.up3_0(x3)], 1))
        x1_1 = self.conv1_1(torch.cat([x1, self.up2_0(x2)], 1))
        x0_1 = self.conv0_1(torch.cat([x0, self.up1_0(x1)], 1))

        if self.use_se:
            x2_1 = self.se2_1(x2_1)
            x1_1 = self.se1_1(x1_1)
            x0_1 = self.se0_1(x0_1)

        x1_2 = self.conv1_2(torch.cat([x1, x1_1, self.up2_1(x2_1)], 1))
        x0_2 = self.conv0_2(torch.cat([x0, x0_1, self.up1_1(x1_1)], 1))

        if self.use_se:
            x1_2 = self.se1_2(x1_2)
            x0_2 = self.se0_2(x0_2)

        x0_3 = self.conv0_3(torch.cat([x0, x0_1, x0_2, self.up1_2(x1_2)], 1))
        if self.use_se:
            x0_3 = self.se0_3(x0_3)

        x0_3 = self._drop(x0_3)
        return self.final(x0_3)


class UNetPP_Decoder_Attn(nn.Module):
    """UNet++ decoder with attention gates on the three encoder skip connections."""

    def __init__(self, num_classes=2, nb=None, dropout=0.0):
        super().__init__()
        if nb is None:
            nb = [8, 16, 32, 64]
        self.nb = nb
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None

        self.up3_0 = nn.ConvTranspose2d(nb[3], nb[2], 2, 2)
        self.up2_0 = nn.ConvTranspose2d(nb[2], nb[1], 2, 2)
        self.up1_0 = nn.ConvTranspose2d(nb[1], nb[0], 2, 2)

        self.up2_1 = nn.ConvTranspose2d(nb[2], nb[1], 2, 2)
        self.up1_1 = nn.ConvTranspose2d(nb[1], nb[0], 2, 2)
        self.up1_2 = nn.ConvTranspose2d(nb[1], nb[0], 2, 2)

        # Attention gates — gating signals come from upsampled coarser features
        self.attn2 = AttentionGate(nb[2], nb[2])   # gate x2 with up(x3)→nb[2]
        self.attn1 = AttentionGate(nb[1], nb[1])   # gate x1 with up(x2)→nb[1]
        self.attn0 = AttentionGate(nb[0], nb[0])   # gate x0 with up(x1)→nb[0]

        self.conv2_1 = ConvBlock(nb[2] * 2, nb[2])
        self.conv1_1 = ConvBlock(nb[1] * 2, nb[1])
        self.conv0_1 = ConvBlock(nb[0] * 2, nb[0])
        self.conv1_2 = ConvBlock(nb[1] * 3, nb[1])
        self.conv0_2 = ConvBlock(nb[0] * 3, nb[0])
        self.conv0_3 = ConvBlock(nb[0] * 4, nb[0])

        self.final = nn.Conv2d(nb[0], num_classes, 1)

    def forward(self, x0, x1, x2, x3):
        # Decode from deepest level up, applying attention to skip connections
        up3 = self.up3_0(x3)                           # B, nb[2], H/4, W/4
        x2_gated = self.attn2(up3, x2)                 # attend to x2
        x2_1 = self.conv2_1(torch.cat([x2_gated, up3], 1))

        up2 = self.up2_0(x2)
        x1_gated = self.attn1(up2, x1)
        x1_1 = self.conv1_1(torch.cat([x1_gated, up2], 1))

        up1 = self.up1_0(x1)
        x0_gated = self.attn0(up1, x0)
        x0_1 = self.conv0_1(torch.cat([x0_gated, up1], 1))

        x1_2 = self.conv1_2(torch.cat([x1, x1_1, self.up2_1(x2_1)], 1))
        x0_2 = self.conv0_2(torch.cat([x0, x0_1, self.up1_1(x1_1)], 1))
        x0_3 = self.conv0_3(torch.cat([x0, x0_1, x0_2, self.up1_2(x1_2)], 1))

        if self.dropout is not None:
            x0_3 = self.dropout(x0_3)
        return self.final(x0_3)


class UNetPP_Decoder_DeepSup(nn.Module):
    """UNet++ decoder with deep supervision: outputs predictions at 3 levels.

    Returns (main_out, ds_out_1, ds_out_2) — three predictions at different depths,
    all upsampled to the original resolution via the final 1×1 conv.
    """

    def __init__(self, num_classes=2, nb=None, block_type="conv",
                 dropout=0.0, se_reduction=4):
        super().__init__()
        if nb is None:
            nb = [8, 16, 32, 64]
        self.nb = nb
        self.use_se = (block_type == "se")
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None

        self.up3_0 = nn.ConvTranspose2d(nb[3], nb[2], 2, 2)
        self.up2_0 = nn.ConvTranspose2d(nb[2], nb[1], 2, 2)
        self.up1_0 = nn.ConvTranspose2d(nb[1], nb[0], 2, 2)

        self.up2_1 = nn.ConvTranspose2d(nb[2], nb[1], 2, 2)
        self.up1_1 = nn.ConvTranspose2d(nb[1], nb[0], 2, 2)
        self.up1_2 = nn.ConvTranspose2d(nb[1], nb[0], 2, 2)

        self.conv2_1 = _make_block(nb[2] * 2, nb[2], block_type)
        self.conv1_1 = _make_block(nb[1] * 2, nb[1], block_type)
        self.conv0_1 = _make_block(nb[0] * 2, nb[0], block_type)
        self.conv1_2 = _make_block(nb[1] * 3, nb[1], block_type)
        self.conv0_2 = _make_block(nb[0] * 3, nb[0], block_type)
        self.conv0_3 = _make_block(nb[0] * 4, nb[0], block_type)

        # Deep supervision heads (1x1 conv to num_classes)
        self.final = nn.Conv2d(nb[0], num_classes, 1)
        self.ds_head_1 = nn.Conv2d(nb[0], num_classes, 1)  # from x0_1
        self.ds_head_2 = nn.Conv2d(nb[0], num_classes, 1)  # from x0_2

        if self.use_se:
            self.se2_1 = SELayer(nb[2], se_reduction)
            self.se1_1 = SELayer(nb[1], se_reduction)
            self.se0_1 = SELayer(nb[0], se_reduction)
            self.se1_2 = SELayer(nb[1], se_reduction)
            self.se0_2 = SELayer(nb[0], se_reduction)
            self.se0_3 = SELayer(nb[0], se_reduction)

    def forward(self, x0, x1, x2, x3):
        x2_1 = self.conv2_1(torch.cat([x2, self.up3_0(x3)], 1))
        x1_1 = self.conv1_1(torch.cat([x1, self.up2_0(x2)], 1))
        x0_1 = self.conv0_1(torch.cat([x0, self.up1_0(x1)], 1))

        if self.use_se:
            x2_1 = self.se2_1(x2_1)
            x1_1 = self.se1_1(x1_1)
            x0_1 = self.se0_1(x0_1)

        x1_2 = self.conv1_2(torch.cat([x1, x1_1, self.up2_1(x2_1)], 1))
        x0_2 = self.conv0_2(torch.cat([x0, x0_1, self.up1_1(x1_1)], 1))

        if self.use_se:
            x1_2 = self.se1_2(x1_2)
            x0_2 = self.se0_2(x0_2)

        x0_3 = self.conv0_3(torch.cat([x0, x0_1, x0_2, self.up1_2(x1_2)], 1))
        if self.use_se:
            x0_3 = self.se0_3(x0_3)

        if self.dropout is not None:
            x0_3 = self.dropout(x0_3)

        return (
            self.final(x0_3),       # main output (deepest: x0_3)
            self.ds_head_1(x0_1),   # deep sup 1 (shallower: x0_1)
            self.ds_head_2(x0_2),   # deep sup 2 (intermediate: x0_2)
        )


# ═══════════════════════════════════════════
#  Dual-Head model variants
# ═══════════════════════════════════════════

class DualHeadUNetPP(nn.Module):
    """Dual-head U-Net++: shared encoder, two independent decoders."""

    def __init__(self, in_ch=3, num_classes=2, nb=None,
                 block_type="conv", dropout=0.0, se_reduction=4):
        super().__init__()
        self.deep_sup = False
        self.encoder = UNetPP_Encoder(
            in_ch=in_ch, nb=nb, block_type=block_type, se_reduction=se_reduction,
        )
        self.decoder_eye = UNetPP_Decoder(
            num_classes=num_classes, nb=nb,
            block_type=block_type, dropout=dropout, se_reduction=se_reduction,
        )
        self.decoder_orb = UNetPP_Decoder(
            num_classes=num_classes, nb=nb,
            block_type=block_type, dropout=dropout, se_reduction=se_reduction,
        )

    def forward(self, x):
        feats = self.encoder(x)
        out_eye = self.decoder_eye(*feats)
        out_orb = self.decoder_orb(*feats)
        return out_eye, out_orb


class DualHeadUNetPP_Attn(nn.Module):
    """Dual-head U-Net++ with attention gates on skip connections."""

    def __init__(self, in_ch=3, num_classes=2, nb=None, dropout=0.0):
        super().__init__()
        self.deep_sup = False
        self.encoder = UNetPP_Encoder(in_ch=in_ch, nb=nb)
        self.decoder_eye = UNetPP_Decoder_Attn(num_classes=num_classes, nb=nb, dropout=dropout)
        self.decoder_orb = UNetPP_Decoder_Attn(num_classes=num_classes, nb=nb, dropout=dropout)

    def forward(self, x):
        feats = self.encoder(x)
        out_eye = self.decoder_eye(*feats)
        out_orb = self.decoder_orb(*feats)
        return out_eye, out_orb


class DualHeadUNetPP_DeepSup(nn.Module):
    """Dual-head U-Net++ with deep supervision.

    forward() returns:
        ((eye_main, eye_ds1, eye_ds2), (orb_main, orb_ds1, orb_ds2))
    """

    def __init__(self, in_ch=3, num_classes=2, nb=None,
                 block_type="conv", dropout=0.0, se_reduction=4):
        super().__init__()
        self.deep_sup = True
        self.encoder = UNetPP_Encoder(
            in_ch=in_ch, nb=nb, block_type=block_type, se_reduction=se_reduction,
        )
        self.decoder_eye = UNetPP_Decoder_DeepSup(
            num_classes=num_classes, nb=nb,
            block_type=block_type, dropout=dropout, se_reduction=se_reduction,
        )
        self.decoder_orb = UNetPP_Decoder_DeepSup(
            num_classes=num_classes, nb=nb,
            block_type=block_type, dropout=dropout, se_reduction=se_reduction,
        )

    def forward(self, x):
        feats = self.encoder(x)
        eye_outs = self.decoder_eye(*feats)   # (main, ds1, ds2)
        orb_outs = self.decoder_orb(*feats)   # (main, ds1, ds2)
        return eye_outs, orb_outs


# ═══════════════════════════════════════════
#  Factory
# ═══════════════════════════════════════════

def build_model(cfg):
    """Build model from config dict.

    model.* keys:
        variant: "standard" | "attention" | "deep_sup" (default "standard")
        channels: [8, 16, 32, 64]
        in_channels: 3
        num_classes: 2
        block_type: "conv" | "residual" | "se" (default "conv")
        dropout: 0.0
        se_reduction: 4
    """
    m_cfg = cfg.get("model", {})
    nb = m_cfg.get("channels", [8, 16, 32, 64])
    in_ch = m_cfg.get("in_channels", 3)
    num_classes = m_cfg.get("num_classes", 2)
    variant = m_cfg.get("variant", "standard")
    block_type = m_cfg.get("block_type", "conv")
    dropout = m_cfg.get("dropout", 0.0)
    se_reduction = m_cfg.get("se_reduction", 4)

    if variant == "attention":
        return DualHeadUNetPP_Attn(
            in_ch=in_ch, num_classes=num_classes, nb=nb, dropout=dropout,
        )
    elif variant == "deep_sup":
        return DualHeadUNetPP_DeepSup(
            in_ch=in_ch, num_classes=num_classes, nb=nb,
            block_type=block_type, dropout=dropout, se_reduction=se_reduction,
        )
    else:  # standard
        return DualHeadUNetPP(
            in_ch=in_ch, num_classes=num_classes, nb=nb,
            block_type=block_type, dropout=dropout, se_reduction=se_reduction,
        )


def init_weights(model, bias_value=-2.0):
    """Initialize decoder final layer biases for imbalanced segmentation."""
    if hasattr(model, 'deep_sup') and model.deep_sup:
        for dec in [model.decoder_eye, model.decoder_orb]:
            nn.init.constant_(dec.final.bias, bias_value)
            nn.init.constant_(dec.ds_head_1.bias, bias_value)
            nn.init.constant_(dec.ds_head_2.bias, bias_value)
    else:
        nn.init.constant_(model.decoder_eye.final.bias, bias_value)
        nn.init.constant_(model.decoder_orb.final.bias, bias_value)
