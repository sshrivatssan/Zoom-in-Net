# Import required libraries for timing, image processing and evaluation.
from io import BytesIO
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import cohen_kappa_score

# Import crop selection functions and network architectures.
from crops import HIGH, eligible_locations, select_peaks
from model import GRADES, ANet, CNet, MNet


# Display training and validation progress in the terminal.
class EpochProgress:
    """Show one terminal line for all training and validation batches."""

    # Initialize epoch details, total batches and starting time.
    def __init__(self, epoch, epochs, total, log_every):
        self.epoch = epoch
        self.epochs = epochs
        self.total = total
        self.log_every = log_every
        self.started = perf_counter()
        self.width = 0

    # Calculate progress percentage and estimated remaining time.
    def show(self, completed, phase):
        fraction = completed / self.total
        filled = int(fraction * 24)
        bar = "#" * filled + "-" * (24 - filled)
        elapsed = perf_counter() - self.started
        eta = (
            f"{elapsed / completed * (self.total - completed) / 60:5.1f} min"
            if completed
            else "      --"
        )

        percent = 100.0 if completed == self.total else min(99.9, 100 * fraction)

        # Update the progress bar
        line = (
            f"Epoch {self.epoch}/{self.epochs} [{bar}] {percent:5.1f}% | "
            f"{phase:10} | {completed:,}/{self.total:,} batches | ETA {eta}"
        )
        self.width = max(self.width, len(line))
        print("\r" + line.ljust(self.width), end="", flush=True)


# Save the checkpoint through a temporary file to prevent incomplete writes.
def save_checkpoint(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


# Calculate Quadratic Weighted Kappa between actual and predicted DR grades.
def qwk(actual, predicted):
    return float(
        cohen_kappa_score(actual, predicted, labels=GRADES, weights="quadratic")
    )


# Convert a PIL image into a PyTorch tensor from HWC to CHW format.
def image_tensor(image):
    return torch.from_numpy(np.array(image)).permute(2, 0, 1)


# Extract high-resolution retinal patches using A-Net gated maps.
def patches_from_maps(gated, originals, settings, *, resized=False):
    patches = {}

    # Prepare a 1230 x 1230 high-resolution image for each eye.
    for eye, original in enumerate(originals):
        high = (
            original
            if resized
            else original.resize((HIGH, HIGH), Image.Resampling.BILINEAR)
        )

        # Apply optional retinal masking to exclude background regions.
        eligible = (
            eligible_locations(high, settings["min_retina_fraction"])
            if settings["retina_mask"]
            else None
        )

        # Select up to four positive peaks from gated maps of grades 1-4.
        for slot, crop in enumerate(select_peaks(gated[eye], eligible)):

            # Encode crops in memory using the same JPEG quality as the training cache.
            with BytesIO() as encoded:
                high.crop(crop["box_1230"]).save(encoded, format="JPEG", quality=95)
                patches[f"crop_{eye}_{slot}"] = np.frombuffer(
                    encoded.getvalue(), dtype=np.uint8
                )

    return patches


# Load trained model weights and switch the network to evaluation mode.
def load_weights(model, state, device):
    model.load_state_dict(state)
    return model.to(device).eval()


# Load a saved checkpoint into CPU memory.
def load_file(path):
    return torch.load(path, map_location="cpu", weights_only=True)


# Initialize C-Net and load its trained parameters.
def make_c(dim, ck, device):
    return load_weights(CNet(dim, pretrained=False), ck["cnet"], device)


# Load M-Net, A-Net and C-Net from a jointly trained checkpoint.
def joint(ck, device):
    m = load_weights(MNet(pretrained=False), ck["mnet"], device)
    a = load_weights(ANet(), ck["anet"], device)
    return m, a, make_c(m.classifier.in_features, ck, device)


# Perform inference and return individual M-Net, A-Net and C-Net logits.
def score(models, x, p, v):
    m, a, c = models

    # Extract spatial feature maps and paired-eye features from M-Net.
    maps, f = m.extract_features(x)

    # Obtain M-Net classification logits.
    z = m.classifier(f).reshape(-1, 5)

    # Obtain A-Net classification scores from spatial feature maps.
    y, _ = a(maps.flatten(0, 1))

    # Return all three network scores for subsequent prediction fusion.
    return z, y, c(p, v, f.flatten(0, 1))