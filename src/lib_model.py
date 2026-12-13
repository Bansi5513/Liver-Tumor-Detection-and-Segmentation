"""Networks, losses, and sliding-window prediction."""
import numpy as np, torch, torch.nn.functional as F
from scipy import ndimage
from monai.networks.nets import UNet, AttentionUnet
from monai.inferers import sliding_window_inference

CH = (16, 32, 64, 128, 256)

class BiasedNet(torch.nn.Module):
    """Wraps a network and adds one learnable output bias. Starting it at a negative value makes the
    model begin by predicting 'no tumor' (prior probability about 2%) instead of 50% everywhere, which
    avoids the slow start and the 'segment the whole liver' trap seen with rare, tiny targets."""
    def __init__(self, net, bias):
        super().__init__(); self.net = net; self.bias = torch.nn.Parameter(torch.tensor(float(bias)))
    def forward(self, x):
        return self.net(x) + self.bias

def build_model(arch="unet", prior_bias=-4.0, channels=None):
    ch = tuple(channels) if channels else CH
    if arch == "attention":
        net = AttentionUnet(spatial_dims=3, in_channels=1, out_channels=1, channels=ch, strides=(2, 2, 2, 2))
    else:
        net = UNet(spatial_dims=3, in_channels=1, out_channels=1, channels=ch, strides=(2, 2, 2, 2),
                   num_res_units=2, norm="instance")
    return BiasedNet(net, prior_bias)

def dice_bce_loss(logits, target, eps=1e-5):
    t = target.float(); p = torch.sigmoid(logits)
    dims = (1, 2, 3, 4)
    dice = 1 - (2 * (p * t).sum(dims) + eps) / (p.sum(dims) + t.sum(dims) + eps)
    return dice.mean() + F.binary_cross_entropy_with_logits(logits, t)

def focal_tversky_loss(logits, target, alpha=0.7, beta=0.3, gamma=0.75, smooth=1.0):
    """alpha weights false negatives, beta false positives; gamma is the focal exponent."""
    t = target.float(); p = torch.sigmoid(logits)
    dims = (1, 2, 3, 4)
    tp = (p * t).sum(dims); fn = ((1 - p) * t).sum(dims); fp = (p * (1 - t)).sum(dims)
    ti = (tp + smooth) / (tp + alpha * fn + beta * fp + smooth)
    return ((1 - ti).clamp(min=1e-6) ** gamma).mean()

def focal_tversky_bce_loss(logits, target, alpha=0.6, beta=0.4, gamma=0.75, bce_weight=1.0):
    """Focal Tversky (favours recall on small tumors) + BCE (keeps training stable and stops over-segmentation)."""
    t = target.float()
    return focal_tversky_loss(logits, t, alpha, beta, gamma) + bce_weight * F.binary_cross_entropy_with_logits(logits, t)

@torch.no_grad()
def predict_volume(model, vol, roi, device, overlap=0.5, amp=True, tta=False):
    """vol: numpy array (D,H,W) in 0-1. Returns a probability map (same shape).
    tta=True averages the prediction with 3 flipped copies (about 4x slower, usually a little better)."""
    model.eval()
    x = torch.from_numpy(np.ascontiguousarray(vol, dtype=np.float32))[None, None].to(device)
    flips = [()] + ([(2,), (3,), (4,)] if tta else [])
    acc = None
    for fl in flips:
        xi = torch.flip(x, fl) if fl else x
        with torch.autocast(device_type=device.type, enabled=(amp and device.type == "cuda")):
            logits = sliding_window_inference(xi, tuple(roi), sw_batch_size=2, predictor=model, overlap=overlap, mode="gaussian")
        p = torch.sigmoid(logits.float())
        p = torch.flip(p, fl) if fl else p
        acc = p if acc is None else acc + p
    return (acc / len(flips))[0, 0].cpu().numpy()

def postprocess_tumor(prob, liver, thr=0.5, min_vox=10, dilate=2):
    """Threshold, keep predictions inside the (slightly dilated) liver, drop tiny components."""
    pred = prob > thr
    if liver is not None:
        pred &= ndimage.binary_dilation(liver > 0, iterations=dilate)
    lab, n = ndimage.label(pred)
    if n:
        sizes = ndimage.sum(pred, lab, range(1, n + 1))
        keep = np.isin(lab, [i + 1 for i, s in enumerate(sizes) if s >= min_vox])
        pred = keep
    return pred.astype(np.uint8)

def largest_component(mask):
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask.astype(np.uint8)
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    return (lab == (1 + int(np.argmax(sizes)))).astype(np.uint8)

def upsample_nearest(mask, shape):
    t = torch.from_numpy(mask.astype(np.float32))[None, None]
    return (F.interpolate(t, size=tuple(int(s) for s in shape), mode="nearest")[0, 0].numpy() > 0.5).astype(np.uint8)
