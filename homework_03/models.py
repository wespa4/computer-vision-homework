import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from dataset import NUM_ANCHORS, xyxy


def conv(in_channels, out_channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    )


class Detector(nn.Module):
    def __init__(self, kind, pretrained=None):
        super().__init__()
        if kind == "scratch":
            channels = (3, 24, 40, 64, 96, 128)
            self.backbone = nn.Sequential(*(
                conv(in_channels, out_channels, stride=2)
                for in_channels, out_channels in zip(channels, channels[1:])
            ))
            input_width = channels[-1]
        elif kind in ("resnet18", "resnet18_stride16"):
            backbone = resnet18(weights=None)
            if pretrained is not None:
                backbone.load_state_dict(torch.load(pretrained, weights_only=True, map_location="cpu"))
            stride16 = kind == "resnet18_stride16"
            self.backbone = nn.Sequential(*list(backbone.children())[:(-3 if stride16 else -2)])
            input_width = 256 if stride16 else 512
        else:
            raise ValueError(f"Unknown detector {kind}")

        output = nn.Conv2d(128, 5 * NUM_ANCHORS, 1)
        with torch.no_grad():
            output.bias.view(NUM_ANCHORS, 5)[:, 4].fill_(-3)
        self.head = nn.Sequential(conv(input_width, 128), output)

    def forward(self, image):
        logits = self.head(self.backbone(image)).permute(0, 2, 3, 1)
        return logits.reshape(*logits.shape[:-1], NUM_ANCHORS, 5)


def decode(xy, log_size, anchors):
    height, width = xy.shape[-4:-2]
    rows = torch.arange(height, device=xy.device, dtype=xy.dtype)
    columns = torch.arange(width, device=xy.device, dtype=xy.dtype)
    y, x = torch.meshgrid(rows, columns, indexing="ij")
    origins = torch.stack((x, y), dim=-1).unsqueeze(-2)
    centers = (xy + origins) / xy.new_tensor([width, height])
    sizes = log_size.clamp(-6, 6).exp() * anchors
    return xyxy(torch.cat((centers, sizes), dim=-1))


def generalized_iou(predicted, actual):
    intersection_size = (torch.minimum(predicted[..., 2:], actual[..., 2:])
                         - torch.maximum(predicted[..., :2], actual[..., :2])).clamp(min=0)
    intersection = intersection_size.prod(dim=-1)
    predicted_area = (predicted[..., 2:] - predicted[..., :2]).prod(dim=-1)
    actual_area = (actual[..., 2:] - actual[..., :2]).prod(dim=-1)
    union = predicted_area + actual_area - intersection
    enclosing = (torch.maximum(predicted[..., 2:], actual[..., 2:])
                 - torch.minimum(predicted[..., :2], actual[..., :2])).prod(dim=-1)
    return intersection / union.clamp(min=1e-8) - (enclosing - union) / enclosing.clamp(min=1e-8)


def detection_loss(logits, targets, anchors):
    positive = targets[..., 4]
    negative = 1 - positive
    count = positive.sum().clamp(min=1)
    objectness = F.binary_cross_entropy_with_logits(logits[..., 4], positive, reduction="none")
    confidence = (objectness * positive).sum() / count
    confidence = confidence + (objectness * negative).sum() / negative.sum().clamp(min=1)
    predicted_boxes = decode(logits[..., :2].sigmoid(), logits[..., 2:4], anchors)
    actual_boxes = decode(targets[..., :2], targets[..., 2:4], anchors)
    giou = ((1 - generalized_iou(predicted_boxes, actual_boxes)) * positive).sum() / count
    center = F.smooth_l1_loss(logits[..., :2].sigmoid(), targets[..., :2], reduction="none").sum(dim=-1)
    size = F.smooth_l1_loss(logits[..., 2:4], targets[..., 2:4], reduction="none").sum(dim=-1)
    return confidence + 3 * giou + ((center + size) * positive).sum() / count
