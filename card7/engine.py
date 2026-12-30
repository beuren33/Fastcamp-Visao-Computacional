import torch


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    # coloca o modelo em modo de treino
    total_loss = 0.0
    tp = 0
    fp = 0
    fn = 0

    for images, masks in loader:
        # para cada batch de imagem e mascara, move os dois para a GPU se tiver
        images = images.to(device)
        masks = masks.to(device)

        # zera o gradiente 
        optimizer.zero_grad()
        # passamos as imagens pelo modelo
        logits = model(images)
        # calculamos a perdaa do modelo, comparando suas previsões com as mascaras
        loss = loss_fn(logits, masks)
        # backpropagation calcula os gradientes para os pesos
        loss.backward()
        # otimizador atualiza os pesos
        optimizer.step()

        # pega a loss da passada e multiplica pelo tamanho de imagens do batch, fazendo assi ma soma do batch, para o caso de um batch ter menos imagens e nao inflar a loss
        total_loss += loss.item() * images.size(0)

        predictions = torch.sigmoid(logits) > 0.5
        targets = masks > 0.5
        tp += ((predictions == 1) & (targets == 1)).sum().item()
        fp += ((predictions == 1) & (targets == 0)).sum().item()
        fn += ((predictions == 0) & (targets == 1)).sum().item()

    mean_loss = total_loss / len(loader.dataset)
    iou = tp / (tp + fp + fn)
    return mean_loss, iou


def validate(model, loader, loss_fn, device):
    model.eval()
    # coloca o modelo em modeo de avaliação
    total_loss = 0.0
    # calculamos os verdadeiros positivos, falsos negativos e falsos negativos
    tp = 0
    fp = 0
    fn = 0

    with torch.no_grad():
        # desliga o gradiente, pois nao vamos treinar
        for images, masks in loader:
            # para cada batch, coloca na GPU
            images = images.to(device)
            masks = masks.to(device)

            # passa as imagens pelo modelo
            logits = model(images)
            #calcula a funcao de perda
            loss = loss_fn(logits, masks)
            # calculamos a loss total
            total_loss += loss.item() * images.size(0)

            # funcao de saida sigmoid(funcao de ativação), devolve qualquer numero para 0-1 
            predictions = torch.sigmoid(logits) > 0.5
            # predicoes pega para cada pixel o true ou false dependendo se valor retornado é menor ou maior que 0.5
            targets = masks > 0.5
            # pegamos os valores reais por pixel da mascara

            tp += ((predictions == 1) & (targets == 1)).sum().item()
            # true positive quando o modelo acertou e era real
            fp += ((predictions == 1) & (targets == 0)).sum().item()
            # false positive quando o modelo previu que era tumor mas nao era
            fn += ((predictions == 0) & (targets == 1)).sum().item()
            # fase negative quando o modelo preveu que nao era e realmente era

    mean_loss = total_loss / len(loader.dataset)
    # loss media por batch
    iou = tp / (tp + fp + fn)
    # formula do IoU
    dice = 2 * tp / (2 * tp + fp + fn)
    # formula do Dice
    return mean_loss, iou, dice


def train(model, train_loader, val_loader, loss_fn, optimizer, device, params):
    best_loss = float("inf")
    early = 0
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
    # reduz o learning rate a cada 3 epocas casoo a val loss nao melhore
    history = {"train_loss": [], "val_loss": [], "train_iou": [], "val_iou": [], "val_dice": []}
    # guarda o historico das epocas
    for epoch in range(params["epochs"]):
        # para cada epoca em x epocas
        train_loss, train_iou = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        # treina uma epoca e recebe a loss
        val_loss, val_iou, val_dice = validate(model, val_loader, loss_fn, device)
        # faz a validação do modelo para dados de validação
        print("epoca", epoch, "loss_treino =", round(train_loss, 4), "loss_val =", round(val_loss, 4), "IoU_treino =", round(train_iou, 4), "IoU_val =", round(val_iou, 4), "Dice_val =", round(val_dice, 4), "lr =", optimizer.param_groups[0]["lr"])
        scheduler.step(val_loss)

        # guarda os resultados da epoca no dicionario
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_iou"].append(train_iou)
        history["val_iou"].append(val_iou)
        history["val_dice"].append(val_dice)

        # model checkpoint
        if val_loss < best_loss:
            best_loss = val_loss
            early = 0
            torch.save(model.state_dict(), params["checkpoint_path"])
        else:
            # se nao é melhor que o melhor dice entao o contador adiciona 1 para o early stopping
            early += 1

        # se em x epocas o modelo nao for melhro que o melhor dice, entao para o treino
        if early == params["patience"]:
            break

    return history
