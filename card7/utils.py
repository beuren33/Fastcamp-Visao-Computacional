import random
import imgaug as ia
import matplotlib.pyplot as plt
import numpy as np
import torch


def set_seed(seed):
    # para a matermos a reprodutibilidade e compararmos os modelos, temos que manter a mesma seed para o embaralhamento dos dados e o augmentation
    # sem isso vamos comparar os modelos com ordens diferentes, o que muda o resultados
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ia.seed(seed)


def get_device():
    # verificamos a disponibilidade de GPU, caso nao tenha usamos CPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    return device


def plot_curves(history, path):
    # plotamos graficos da funcao de perda, e do IOU e Dice
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="treino")
    plt.plot(history["val_loss"], label="validacao")
    plt.title("loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history["train_iou"], label="iou treino")
    plt.plot(history["val_iou"], label="iou validacao")
    plt.plot(history["val_dice"], label="dice validacao")
    plt.title("metricas")
    plt.legend()

    plt.savefig(path)
    plt.close()
