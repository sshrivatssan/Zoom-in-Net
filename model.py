import timm
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


# M-Net: Extract whole-image features and perform paired-eye classification.
class MNet(nn.Module):

    # Initialize Inception-ResNet-v2, feature projection and classification layers.
    def __init__(self, pretrained=True):
        super().__init__()

        self.backbone = timm.create_model(
            "inception_resnet_v2.tf_in1k",
            pretrained=pretrained,
            num_classes=0
        )

        self.projection = nn.Conv2d(
            self.backbone.num_features,
            1024,
            kernel_size=1
        )

        self.classifier = nn.Linear(2048, 5)

        config = self.backbone.pretrained_cfg

        self.register_buffer(
            "mean",
            torch.tensor(config["mean"]).view(1, 3, 1, 1)
        )

        self.register_buffer(
            "std",
            torch.tensor(config["std"]).view(1, 3, 1, 1)
        )

    # Extract spatial feature maps and concatenate pooled features from both eyes.
    def extract_features(self, images):
        if images.ndim != 5 or images.shape[1:] != (2, 3, 492, 492):
            raise ValueError(
                "Expected image shape (batch, 2, 3, 492, 492)."
            )

        batch = images.shape[0]

        eyes = images.flatten(0, 1)

        eyes = (eyes - self.mean) / self.std

        maps = self.projection(
            self.backbone.forward_features(eyes)
        )

        if maps.shape[-2:] != (14, 14):
            raise RuntimeError(
                f"Expected a 14 × 14 feature grid, got {maps.shape[-2:]}."
            )

        pooled = maps.mean(dim=(-2, -1)).reshape(batch, 2, 1024)

        paired = torch.cat(
            (pooled, pooled.flip(dims=(1,))),
            dim=-1
        )

        return maps.reshape(batch, 2, 1024, 14, 14), paired

    # Predict five DR class scores for each eye using paired-eye features.
    def forward(self, images):
        _, paired = self.extract_features(images)

        return self.classifier(paired)


# A-Net: Generate class-specific score, attention and gated maps.
class ANet(nn.Module):

    # Initialize the score branch and spatial attention branch.
    def __init__(self):
        super().__init__()

        self.score = nn.Conv2d(1024, 5, 1)

        self.attention = nn.Sequential(
            nn.Conv2d(1024, 1024, 3, padding=1, bias=False),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),

            nn.Conv2d(1024, 1024, 3, padding=1, bias=False),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),

            nn.Conv2d(1024, 5, 1),
        )

    # Apply spatial softmax and compute attention-weighted classification scores.
    def forward(self, features):
        scores = self.score(features)

        raw = self.attention(features)

        attention = raw.flatten(2).softmax(dim=-1).reshape_as(raw)

        gated = scores * attention

        return gated.sum(dim=(-2, -1)), (scores, attention, gated)


# Extract M-Net feature maps and classification scores without computing gradients.
def frozen_features(mnet, images):
    with torch.no_grad():
        maps, paired_features = mnet.extract_features(images)

        logits = mnet.classifier(paired_features).reshape(-1, 5)

    return maps.flatten(0, 1), logits


GRADES = list(range(5))


# C-Net: Extract high-resolution crop features and combine them with M-Net features.
class CNet(nn.Module):

    # Initialize Inception-v3 and the zero-initialized feature fusion classifier.
    def __init__(self, paired_dim, pretrained=True):
        super().__init__()

        self.backbone = timm.create_model(
            "inception_v3",
            pretrained=pretrained,
            num_classes=0
        )

        self.classifier = nn.Linear(
            paired_dim + self.backbone.num_features,
            len(GRADES)
        )

        nn.init.zeros_(self.classifier.weight)

        nn.init.zeros_(self.classifier.bias)

        config = self.backbone.pretrained_cfg

        self.register_buffer(
            "mean",
            torch.tensor(config["mean"]).reshape(1, 3, 1, 1)
        )

        self.register_buffer(
            "std",
            torch.tensor(config["std"]).reshape(1, 3, 1, 1)
        )

    # Extract valid crop features, apply max pooling and fuse with paired-eye features.
    def forward(self, patches, valid, paired):
        if not valid.any():
            return paired.new_zeros(
                (paired.shape[0], len(GRADES))
            )

        pixels = patches[valid].float() / 255.0

        pixels = (pixels - self.mean) / self.std

        vectors = torch.cat(
            [
                checkpoint(
                    self.backbone,
                    chunk,
                    use_reentrant=False
                )
                if self.training
                else self.backbone(chunk)
                for chunk in pixels.split(2)
            ]
        )

        slots = vectors.new_full(
            (*valid.shape, vectors.shape[-1]),
            -torch.inf
        )

        slots[valid] = vectors

        present = valid.any(dim=1, keepdim=True)

        pooled = slots.amax(dim=1)

        pooled = torch.where(
            present,
            pooled,
            torch.zeros_like(pooled)
        )

        scores = self.classifier(
            torch.cat((paired, pooled), dim=1)
        )

        return scores * present