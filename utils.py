from matplotlib import patches, pyplot as plt
import numpy as np
import torch
from torch import nn


def iou(box1: torch.Tensor, box2: torch.Tensor, is_pred=True):
    if is_pred:
        # IoU score for prediction and label
        # box1 (prediction) and box2 (label) are both in [x, y, width, height] format

        # Box coordinates of prediction
        b1_x1 = box1[..., 0:1] - box1[..., 2:3] / 2
        b1_y1 = box1[..., 1:2] - box1[..., 3:4] / 2
        b1_x2 = box1[..., 0:1] + box1[..., 2:3] / 2
        b1_y2 = box1[..., 1:2] + box1[..., 3:4] / 2

        # Box coordinates of ground truth
        b2_x1 = box2[..., 0:1] - box2[..., 2:3] / 2
        b2_y1 = box2[..., 1:2] - box2[..., 3:4] / 2
        b2_x2 = box2[..., 0:1] + box2[..., 2:3] / 2
        b2_y2 = box2[..., 1:2] + box2[..., 3:4] / 2

        # Get the coordinates of the intersection rectangle
        x1 = torch.max(b1_x1, b2_x1)
        y1 = torch.max(b1_y1, b2_y1)
        x2 = torch.min(b1_x2, b2_x2)
        y2 = torch.min(b1_y2, b2_y2)
        # Make sure the intersection is at least 0
        intersection = (x2 - x1).clamp(0) * (y2 - y1).clamp(0)

        # Calculate the union area
        box1_area = abs((b1_x2 - b1_x1) * (b1_y2 - b1_y1))
        box2_area = abs((b2_x2 - b2_x1) * (b2_y2 - b2_y1))
        union = box1_area + box2_area - intersection

        # Calculate the IoU score
        epsilon = 1e-6
        iou_score = intersection / (union + epsilon)
        # Return IoU score
        return iou_score

    else:
        # IoU score based on width and height of bounding boxes

        # Calculate intersection area
        intersection_area = torch.min(box1[..., 0], box2[..., 0]) * torch.min(
            box1[..., 1], box2[..., 1]
        )

        # Calculate union area
        box1_area = box1[..., 0] * box1[..., 1]
        box2_area = box2[..., 0] * box2[..., 1]
        union_area = box1_area + box2_area - intersection_area

        # Calculate IoU score
        iou_score = intersection_area / union_area

        # Return IoU score
        return iou_score


def nms(bboxes, iou_threshold, threshold):
    bboxes = [box for box in bboxes if box[-1] > threshold]
    bboxes = sorted(bboxes, key=lambda x: x[-1], reverse=True)
    bboxes_nms = []

    while bboxes:
        first_box = bboxes.pop(0)
        bboxes_nms.append(first_box)

        new_bboxes = []

        for box in bboxes:
            iou_value = iou(
                torch.tensor(first_box[:4]),
                torch.tensor(box[:4]),
                is_pred=True,
            )

            if iou_value <= iou_threshold:
                new_bboxes.append(box)
        bboxes = new_bboxes

    return bboxes_nms


def convert_cells_to_bboxes(predictions, anchors, s, is_predictions=True):
    batch_size = predictions.shape[0]
    num_anchors = len(anchors)
    box_predictions = predictions[..., 0:4]
    if is_predictions:
        anchors = anchors.reshape(1, len(anchors), 1, 1, 2)
        box_predictions[..., 0:2] = torch.sigmoid(box_predictions[..., 0:2])
        box_predictions[..., 2:] = torch.exp(box_predictions[..., 2:]) * anchors
        scores = torch.sigmoid(predictions[..., 4:5])
    else:
        scores = predictions[..., 4:5]

    cell_indices = (
        torch.arange(s)
        .repeat(predictions.shape[0], 3, s, 1)
        .unsqueeze(-1)
        .to(predictions.device)
    )

    x = 1 / s * (box_predictions[..., 0:1] + cell_indices)
    y = 1 / s * (box_predictions[..., 1:2] + cell_indices.permute(0, 1, 3, 2, 4))
    width_height = 1 / s * box_predictions[..., 2:4]

    converted_bboxes = torch.cat((x, y, width_height, scores), dim=-1).reshape(
        batch_size, num_anchors * s * s, 5
    )
    return converted_bboxes.tolist()


def plot_image(image, boxes):
    img = np.array(image)
    h, w, _ = img.shape
    _, ax = plt.subplots(1)

    ax.imshow(img)
    for box in boxes:
        probability = box[-1]
        box = box[:-1]
        upper_left_x = box[0] - box[2] / 2
        upper_left_y = box[1] - box[3] / 2
        rect = patches.Rectangle(
            (upper_left_x * w, upper_left_y * h),
            box[2] * w,
            box[3] * h,
            linewidth=2,
            edgecolor="red",
            facecolor="none",
        )
        ax.add_patch(rect)

        plt.text(
            upper_left_x * w + 15,
            upper_left_y * h - 15,
            s=str(round(probability, 2)),
            color="green",
            verticalalignment="top",
        )
    plt.show()
    return ax


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    filename: str = "my_checkpoint.pth.tar",
):
    print("==> Saving checkpoint")
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    torch.save(checkpoint, filename)


def load_checkpoint(
    checkpoint_file: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    lr: float,
    device="cpu",
):
    print("==> Loading checkpoint")
    checkpoint = torch.load(checkpoint_file, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
