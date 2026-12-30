import segmentation_models_pytorch as smp

# para o projeto foi selecionado 3 encoders diferentes, e mais i MIT que é parte da arquitetura SegFormer
# todos sao treinados no imagenet
encoders = {
    "resnet50": "resnet50",
    "convnext": "tu-convnext_tiny.fb_in1k",
    "swin": "tu-swin_tiny_patch4_window7_224.ms_in1k",
    "mit": "mit_b2",
}

# decoders seguem os das arquiteturas escolhidas
# U-Net, U-Net++ e SegFormer
decoders = {
    "unet": smp.Unet,
    "unetplusplus": smp.UnetPlusPlus,
    "segformer": smp.Segformer,
}

models = [
    ("resnet50", "unet"),
    ("resnet50", "unetplusplus"),
    ("resnet50", "segformer"),
    ("convnext", "unet"),
    ("convnext", "unetplusplus"),
    ("convnext", "segformer"),
    ("swin", "unet"),
    ("swin", "unetplusplus"),
    ("swin", "segformer"),
    ("mit", "segformer"),
]

# fazendo o modelo, juntando encoder e decoder
def build_model(encoder, decoder, device):
    kwargs = {}
    # kwargs é argumentos adicionais passados durante a funcao
    if encoder == "swin":
        # se for o modelo swin colocamos o img size para 256
        # precisamos disso pois o swin por padrao é 224, e ao montar os patches das imagens de entrada ele precisa ser setado como input size para 256
        kwargs["img_size"] = 256

     
    model = decoders[decoder](encoders[encoder], encoder_weights="imagenet", in_channels=3, classes=1, **kwargs)
    # pega o decoder no dicionario, o encoder tambem, os pesos pre treinado do encoder todos sao imagenet, com 3 canais de entrada(RGB) e apenas uma classe
    model = model.to(device)
    # coloca o modelo para a GPU se tiver
    return model
