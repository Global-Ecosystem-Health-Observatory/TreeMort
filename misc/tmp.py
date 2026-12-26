import torch
import torch.nn.functional as F
import numpy as np
from skimage.metrics import structural_similarity as ssim

from treemort.utils.metrics import apply_activation

def layer_index(name):
    return {"layer1": 0, "layer2": 1, "layer3": 2, "layer4": 3}[name]
    
def compute_attention_map(feature_map):
    attention = feature_map.norm(dim=1, keepdim=True)  # (B, 1, H, W)
    attention_min = attention.view(attention.size(0), -1).min(dim=1, keepdim=True)[0].view(-1, 1, 1, 1)
    attention_max = attention.view(attention.size(0), -1).max(dim=1, keepdim=True)[0].view(-1, 1, 1, 1)
    attention = (attention - attention_min) / (attention_max - attention_min + 1e-5)
    return attention

def compute_layerwise_ssim(model1, model2, dataloader, device="cuda", layer_names=["layer1", "layer2", "layer3", "layer4"]):
    model1.eval()
    model2.eval()
    model1.to(device)
    model2.to(device)

    results = {}

    for layer_name in layer_names:
        ssim_scores = []

        for batch in dataloader:
            images, _ = batch
            images = images.to(device)

            with torch.no_grad():
                _, features1 = model1(images)
                _, features2 = model2(images)

            fmap1 = features1[layer_index(layer_name)]
            fmap2 = features2[layer_index(layer_name)]

            attn1 = compute_attention_map(fmap1)
            attn2 = compute_attention_map(fmap2)

            attn1_up = F.interpolate(attn1, size=images.shape[2:], mode='bilinear', align_corners=False)
            attn2_up = F.interpolate(attn2, size=images.shape[2:], mode='bilinear', align_corners=False)

            for i in range(images.size(0)):
                a1 = attn1_up[i, 0].cpu().numpy()
                a2 = attn2_up[i, 0].cpu().numpy()
                score = ssim(a1, a2, data_range=1.0)
                ssim_scores.append(score)

            break  # Only one batch for quick evaluation

        results[layer_name] = np.mean(ssim_scores)

    return results


import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from skimage.measure import find_contours
import numpy as np
import random
import os

def visualize_attention_dual_figures(
    teacher_model,
    student_finetune,
    student_kd,
    dataloader,
    layer_names=["layer3", "layer4"],
    device="cuda",
    save_path=None,
    n_samples=3,
    seed=42,
    pred_activation="sigmoid",
):
    teacher_model.eval()
    student_finetune.eval()
    student_kd.eval()
    teacher_model.to(device)
    student_finetune.to(device)
    student_kd.to(device)

    # Step 1: Collect samples with dead trees
    valid_samples = []
    with torch.no_grad():
        for batch in dataloader:
            images, masks = batch
            masks_bin = masks[:, 0, :, :]  # binary mask
            for i in range(images.size(0)):
                if masks_bin[i].sum() > 0:
                    valid_samples.append((images[i], masks[i]))
            if len(valid_samples) >= 100:
                break

    if len(valid_samples) < n_samples:
        print("Not enough valid samples found.")
        return

    # Step 2: Deterministic selection
    random.seed(seed)
    selected = random.sample(valid_samples, n_samples)

    def compute_attention(model, img_tensor):
        with torch.no_grad():
            _, feats = model(img_tensor.unsqueeze(0).to(device))
            fmap = feats[layer_index(layer_names[0])]  # (1, C, H, W)
            attn = fmap.norm(dim=1, keepdim=True)
            attn_min = attn.view(1, -1).min(1)[0].view(1, 1, 1, 1)
            attn_max = attn.view(1, -1).max(1)[0].view(1, 1, 1, 1)
            attn = (attn - attn_min) / (attn_max - attn_min + 1e-5)
            return F.interpolate(attn, size=img_tensor.shape[1:], mode='bilinear', align_corners=False)[0, 0].cpu().numpy()

    # Helper: whitewash the background and keep the focus region (mask==1) at original intensity
    def _whitewash_with_focus(composite_img, focus_mask=None, bg_alpha=0.6):
        """Blend the composite image with white to fade the background.
        If focus_mask is provided (H, W) in {0,1}, keep those pixels unfaded.
        bg_alpha in [0,1]: higher = more whitewashed.
        """
        white = np.ones_like(composite_img)
        faded = composite_img * (1.0 - bg_alpha) + white * bg_alpha
        if focus_mask is None:
            return faded
        mask3 = np.repeat((focus_mask > 0)[..., None], 3, axis=2)
        out = faded.copy()
        out[mask3] = composite_img[mask3]
        return out

    sample = 1
    for img, mask in selected:
        # Composite image: NIR+R+G
        composite = img[[0, 1, 2]].cpu().permute(1, 2, 0).numpy()  # NIR, R, G
        composite = (composite - composite.min()) / (composite.max() - composite.min() + 1e-5)
        gt = mask[0].cpu().numpy()
        # Ignore partial/edge annotations using buffer mask in channel 3
        buffer_mask = mask[3].cpu().numpy()
        gt_vis = np.where(buffer_mask > 0, 0, gt).astype(gt.dtype)

        with torch.no_grad():
            logits_teacher, feat_teacher = teacher_model(img.unsqueeze(0).to(device))
            logits_finetune, feat_finetune = student_finetune(img.unsqueeze(0).to(device))
            logits_kd, feat_kd = student_kd(img.unsqueeze(0).to(device))
        # Convert logits -> probability maps (consistent with inference path: apply_activation on channel 0), then threshold
        def logits_to_predmap(logits, activation="sigmoid"):
            probs = apply_activation(logits[:, 0:1, ...], activation=activation)
            return probs[0, 0].detach().cpu().numpy()

        def predmap_to_mask(pred_map, threshold=0.5):
            return (pred_map >= threshold).astype(np.float32)

        pmap_teacher = logits_to_predmap(logits_teacher, activation=pred_activation)
        pmap_finetune = logits_to_predmap(logits_finetune, activation=pred_activation)
        pmap_kd = logits_to_predmap(logits_kd, activation=pred_activation)

        pred_teacher = predmap_to_mask(pmap_teacher, threshold=0.5)
        pred_finetune = predmap_to_mask(pmap_finetune, threshold=0.5)
        pred_kd = predmap_to_mask(pmap_kd, threshold=0.5)

        # --- First figure: Overlay predictions and annotations ---
        from skimage.measure import find_contours
        import matplotlib.patches as patches
        plt.figure(figsize=(18, 4))
        # 1. Composite image
        plt.subplot(1, 5, 1)
        plt.imshow(composite)
        plt.title("Input NIR+R+G")
        plt.axis("off")
        # 2. Composite + Ground Truth (Red)
        plt.subplot(1, 5, 2)
        bg_img = _whitewash_with_focus(composite, gt_vis, bg_alpha=0.6)
        plt.imshow(bg_img)
        # Fill mask with transparent overlay
        masked_gt = np.ma.masked_where(gt_vis == 0, gt_vis)
        plt.imshow(masked_gt, cmap='Reds', alpha=0.3, interpolation="none")
        # Draw thicker contour
        for contour in find_contours(gt_vis, 0.5):
            plt.plot(contour[:, 1], contour[:, 0], color='red', linewidth=2.5)
        plt.title("Ground Truth")
        plt.axis("off")
        # 3. Composite + Baseline Prediction (Blue)
        plt.subplot(1, 5, 3)
        bg_img = _whitewash_with_focus(composite, pred_teacher, bg_alpha=0.6)
        plt.imshow(bg_img)
        masked_teacher = np.ma.masked_where(pred_teacher == 0, pred_teacher)
        plt.imshow(masked_teacher, cmap='Blues', alpha=0.3, interpolation="none")
        for contour in find_contours(pred_teacher, 0.5):
            plt.plot(contour[:, 1], contour[:, 0], color='blue', linewidth=2.5)
        plt.title("Baseline Prediction")
        plt.axis("off")
        # 4. Composite + Finetune Prediction (Green)
        plt.subplot(1, 5, 4)
        bg_img = _whitewash_with_focus(composite, pred_finetune, bg_alpha=0.6)
        plt.imshow(bg_img)
        masked_finetune = np.ma.masked_where(pred_finetune == 0, pred_finetune)
        plt.imshow(masked_finetune, cmap='Greens', alpha=0.3, interpolation="none")
        for contour in find_contours(pred_finetune, 0.5):
            plt.plot(contour[:, 1], contour[:, 0], color='green', linewidth=2.5)
        plt.title("Finetune Prediction")
        plt.axis("off")
        # 5. Composite + Feature-KD Prediction (Purple)
        plt.subplot(1, 5, 5)
        bg_img = _whitewash_with_focus(composite, pred_kd, bg_alpha=0.6)
        plt.imshow(bg_img)
        masked_kd = np.ma.masked_where(pred_kd == 0, pred_kd)
        plt.imshow(masked_kd, cmap='Purples', alpha=0.3, interpolation="none")
        for contour in find_contours(pred_kd, 0.5):
            plt.plot(contour[:, 1], contour[:, 0], color='purple', linewidth=2.5)
        plt.title("Feature-KD Prediction")
        plt.axis("off")
        plt.tight_layout(h_pad=1.0, w_pad=2.0)
        if save_path:
            dir_name, base_name = os.path.split(str(save_path))
            file_root, file_ext = os.path.splitext(base_name)
            overlay_file_name = f"{file_root}_overlay_sample_{sample}{file_ext}"
            overlay_path = os.path.join(dir_name, overlay_file_name)
            plt.savefig(overlay_path, dpi=300)
            print(f"Saved overlay plot to {overlay_path}")
        else:
            plt.show()
        plt.close()

        # --- Second figure: Attention maps for each layer ---
        plt.figure(figsize=(18, 8))
        subplot_idx = 1
        for lidx, layer_name in enumerate(layer_names):
            # Compute attention maps for this layer
            def get_attn(model):
                with torch.no_grad():
                    _, feats = model(img.unsqueeze(0).to(device))
                    fmap = feats[layer_index(layer_name)]
                    attn = fmap.norm(dim=1, keepdim=True)
                    attn_min = attn.view(1, -1).min(1)[0].view(1, 1, 1, 1)
                    attn_max = attn.view(1, -1).max(1)[0].view(1, 1, 1, 1)
                    attn = (attn - attn_min) / (attn_max - attn_min + 1e-5)
                    return F.interpolate(attn, size=img.shape[1:], mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
            attn_teacher = get_attn(teacher_model)
            attn_finetune = get_attn(student_finetune)
            attn_kd = get_attn(student_kd)
            # 1. Composite + Baseline Attention
            plt.subplot(2, 3, subplot_idx)
            plt.imshow(composite)
            plt.imshow(attn_teacher, cmap='jet', alpha=0.5, interpolation="none")
            plt.title(f"Baseline Attention @{layer_name}")
            plt.axis("off")
            subplot_idx += 1
            # 2. Composite + Finetune Attention
            plt.subplot(2, 3, subplot_idx)
            plt.imshow(composite)
            plt.imshow(attn_finetune, cmap='jet', alpha=0.5, interpolation="none")
            plt.title(f"Finetune Attention @{layer_name}")
            plt.axis("off")
            subplot_idx += 1
            # 3. Composite + Feature-KD Attention
            plt.subplot(2, 3, subplot_idx)
            plt.imshow(composite)
            plt.imshow(attn_kd, cmap='jet', alpha=0.5, interpolation="none")
            plt.title(f"Feature-KD Attention @{layer_name}")
            plt.axis("off")
            subplot_idx += 1
        plt.tight_layout()
        if save_path:
            dir_name, base_name = os.path.split(str(save_path))
            file_root, file_ext = os.path.splitext(base_name)
            attn_file_name = f"{file_root}_attention_sample_{sample}{file_ext}"
            attn_path = os.path.join(dir_name, attn_file_name)
            plt.savefig(attn_path, dpi=300)
            print(f"Saved attention map plot to {attn_path}")
        else:
            plt.show()
        plt.close()
        sample += 1


import torch

from treemort.utils.config import setup, expand_path
from treemort.data.loader import prepare_datasets
from treemort.modeling.builder import resume_or_load

from pathlib import Path

id2label = {0: "alive", 1: "dead"}

device = torch.device("cpu")

config_file_path = expand_path("${TREEMORT_REPO_PATH}/configs/model/flair_unet.txt")
data_config_file_path = expand_path("${TREEMORT_REPO_PATH}/configs/data/finland.txt")

conf = setup(config_file_path, data_config=data_config_file_path)

conf.output_dir = "/scratch/project_462000684/rahmanan/output"

train_loader, val_loader, test_loader = prepare_datasets(conf)

conf.best_model = "best.weights.poland.transfer_nd.pth"
student_finetuned, teacher_model, _, _, _, _, _ = resume_or_load(conf, id2label, len(train_loader), device)

conf.best_model = "best.weights.poland.feature_nd_full.pth"
student_kd, teacher_model, _, _, _, _, _ = resume_or_load(conf, id2label, len(train_loader), device)

output_dir = Path("/scratch/project_462000684/rahmanan/output")
figure_dir = Path("/scratch/project_462000684/rahmanan/output/figures")

visualize_attention_dual_figures(
    teacher_model=teacher_model,
    student_finetune=student_finetuned,
    student_kd=student_kd,
    dataloader=test_loader,
    layer_names=["layer3", "layer4"],
    device=device,
    save_path=figure_dir / "attention_map_consistency.png",
    n_samples=10,
    seed=113
)