import segmentation_models_pytorch as smp
import torch.nn as nn

# a loss DiceBCE, combina dois tipos de loss, a Dice e a Binary Cross Entropy
# elas sao combinadas pelo motivo de que o BCE compara pixel a pixel, de forma que, se a imagem tem 60 mil pixels, e mil sao tumor, a media que ela tira no final, infla o resultado para fundo,
#fazendo assim com que, se o modelo chutasse somente fundo, acertaria a maioria dos pixels
# A Dice mede a interceção do que o modelo previu com a mascara, ou seja o que ela acertou, sem olhar para o fundo, ela nao fica sozinha por que temos imagesn sem tumor o que resultaria em loss 0
class DiceBCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.dice = smp.losses.DiceLoss(mode="binary")
        # pegamos as duas funcoes de perda do proprio pytorch
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, masks):
        # passamos os logits e mascaras para cada funcao, e depois somamos seus resultados, assim tendo uma unica loss final    
        dice_loss = self.dice(logits, masks)
        bce_loss = self.bce(logits, masks)
        return dice_loss + bce_loss
