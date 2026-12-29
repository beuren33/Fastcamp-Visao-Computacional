import glob
import random
import cv2
import imgaug.augmenters as iaa
import torch
from imgaug.augmentables.segmaps import SegmentationMapsOnImage
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

label_map = {0: "fundo", 1: "tumor"}
# o label map serve para mapearmos cada pixel na imagem, como fundo e tumor

# essa trnasformação é necessaria pois usar modelo pré-treinados exige como entrada os dados no formato de tensor
# e tambem o que pode mehorar o desempenho em fine-tuning, a normalização
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# o augmentation são peuanas modificações nas imagens para que consiguimos aumentar nossa variedade e tambem a base de imagens
augmentation = iaa.Sequential([
    iaa.Fliplr(0.5),
    # espelha na horizonal, ou seja inverte o tumor de lado
    iaa.Affine(scale=(0.8, 1.2), rotate=(-15, 15)),
    # modificamos o tamanho e tambem uma leve rotação

    # tambem modificamos o brilho e contraste
    iaa.Sometimes(0.5, iaa.Multiply((0.9, 1.1))),
    iaa.Sometimes(0.5, iaa.LinearContrast((0.9, 1.1))),
])

# classe para o dataset
class MRIDataset(Dataset):
    def __init__(self, pairs, augment=False):
        # metodo contrutor, recebe as imagens e mascaras
        # e tambem se deve aplicar o augmentation
        self.pairs = pairs
        self.augment = augment

    def __len__(self):
        # tamanho da base
        return len(self.pairs)

    def __getitem__(self, index):
        # pegando o par de imagem e mascara pelo indice
        image_path, mask_path = self.pairs[index]
        # le a imagem
        image = cv2.imread(image_path)
        #converte de BGR para RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # le a mascara
        mask = cv2.imread(mask_path, 0)

        # para cada pixel na imagem, retorna True para tumor, e False para fundo
        # depois converte True para 1 e False para 0
        mask = (mask > 0).astype("uint8")

        if self.augment:
            # se augment for True
            # converte para um formato do imgaug para receber as mesmas transformações
            segmap = SegmentationMapsOnImage(mask, shape=image.shape)
            # aplica o augmentation na imagem e na mascara, mesmas trasnformações para ambos
            image, segmap = augmentation(image=image, segmentation_maps=segmap)
            mask = segmap.get_arr()
            # pegando a mascara como um array

        image = transform(image)
        # aplicando a transformação para tensor e normalização
        mask = torch.from_numpy(mask).float().unsqueeze(0)
        # transformamos a mascara em tensor, depois para float e adicionamos um canal no incio

        return image, mask
        # retorna a imagem e mascara ja aplicadas com o augmentation


def load_patients():
    patients = {}
    # para evitar vazamento, sera selecionado por pacientes as imagens
    for folder in sorted(glob.glob("data/kaggle_3m/TCGA*")):
        # para cada pasta de pessoa, pegamos as mascaras
        masks = sorted(glob.glob(folder + "/*_mask.tif"))
        patients[folder] = tuple((mask.replace("_mask", ""), mask) for mask in masks)
        # adicionamos ao dicionario, por pessoa, as tuplas contendo a imagem original e a sua respectiva mascara
    return patients


def split_patients(patients, seed = 33):
    names = list(patients)
    # pegamos os pacientes
    random.seed(seed)
    random.shuffle(names)
    # embaralhamos os nomes


    # a divisao é 80/10/10
    train = [pair for name in names[:88] for pair in patients[name]]
    # para cada pessoa, pega todos os pares de imagem e mascara para essa pessoa
    # o mesmo serev para a validação e teste
    val = [pair for name in names[88:99] for pair in patients[name]]
    test = [pair for name in names[99:] for pair in patients[name]]
    return train, val, test


def create_dataloaders(batch_size):
    # vamos criar os batches que vao para o treino
    patients = load_patients()
    # carrega os pacientes e suas imagens e mascaras
    train, val, test = split_patients(patients)
    # separamos os dados
    train_tumor = [pair for pair in train if cv2.imread(pair[1], 0).max() > 0]
    # pegamos todos os pares de imagem e mascara presentes na parte de treino que tenham tumor para aplicar o augmentation

    train_dataset = MRIDataset(train, augment=True) + MRIDataset(train_tumor, augment=True)
    # para a parte do treino, pegamos o treino completo sem augmentation e juntamos as imagens que tem tumor que passaram pelo augmentation
    val_dataset = MRIDataset(val)
    # criação do dataset de validação
    test_dataset = MRIDataset(test)
    # dataset de teste

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    # criamos os batches através do loader e embaralhamos
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    return train_loader, val_loader, test_loader
