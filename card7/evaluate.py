from statistics import median

import matplotlib.pyplot as plt
import torch

from dataset import create_dataloaders
from model import build_model, models
from utils import get_device


def evaluate(model, loader, device):
    model.eval()
    tp = 0
    fp = 0
    fn = 0
    tn = 0

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)
            predictions = torch.sigmoid(logits) > 0.5
            targets = masks > 0.5

            tp += ((predictions == 1) & (targets == 1)).sum().item()
            fp += ((predictions == 1) & (targets == 0)).sum().item()
            fn += ((predictions == 0) & (targets == 1)).sum().item()
            tn += ((predictions == 0) & (targets == 0)).sum().item()

    iou = tp / (tp + fp + fn)
    dice = 2 * tp / (2 * tp + fp + fn)
    matrix = [[tn, fp], [fn, tp]]
    return iou, dice, matrix


def plot_confusion_matrix(matrix, path):
    percentages = [[value / sum(row) * 100 for value in row] for row in matrix]

    plt.imshow(percentages, cmap="Blues", vmin=0, vmax=100)
    for row in range(2):
        for column in range(2):
            plt.text(column, row, f"{percentages[row][column]:.2f}%", ha="center", color="red")

    plt.xticks([0, 1], ["fundo", "tumor"])
    plt.yticks([0, 1], ["fundo", "tumor"])
    plt.xlabel("previsto")
    plt.ylabel("real")
    plt.savefig(path)
    plt.close()


def main(batch_size, seeds):
    device = get_device()
    train_loader, val_loader, test_loader = create_dataloaders(batch_size)

    for encoder, decoder in models:
        val_dices = []
        test_ious = []
        test_dices = []

        for seed in seeds:
            name = f"outputs/{encoder}_{decoder}_{seed}"
            model = build_model(encoder, decoder, device)
            weights = torch.load(f"{name}.pt", map_location=device, weights_only=True)
            model.load_state_dict(weights)

            val_iou, val_dice, val_matrix = evaluate(model, val_loader, device)
            test_iou, test_dice, test_matrix = evaluate(model, test_loader, device)
            plot_confusion_matrix(test_matrix, f"{name}_matriz.png")

            val_dices.append(val_dice)
            test_ious.append(test_iou)
            test_dices.append(test_dice)

        print(encoder, decoder)
        print("validacao dice", median(val_dices))
        print("teste iou", median(test_ious), "dice", median(test_dices))


if __name__ == "__main__":
    main(16, [33, 100, 1001])
