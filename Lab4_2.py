## SCRIPT ENTREGA 2 LAB 4

# ---- Librerías ----
import os 
from pathlib import Path
import zipfile
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

import torch 
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils
from PIL import Image


if __name__ == '__main__':

    import os 
    from pathlib import Path
    import zipfile
    import pandas as pd
    import matplotlib.pyplot as plt
    import numpy as np

    import torch 
    import torch.nn as nn
    import torch.optim as optim 
    from torchvision import datasets, transforms, utils
    from PIL import Image
    from torch.utils.data import Dataset, DataLoader, random_split
    import torch.nn.functional as F

    # --- CONFIGURACIÓN DE RUTAS ---
    csv_path = r'c:\Users\albap\OneDrive\Escritorio\Bootcamp IA\SPRINT 2\Lab 4\Entrega2\archive\sign_mnist_train.csv'
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"No encuentro {csv_path}. Descárgalo desde Kaggle y colócalo en este directorio.")

    df = pd.read_csv(csv_path) 
    labels = df['label'].values
    pixels = df.drop(columns = 'label').to_numpy(dtype=np.uint8)
    images = pixels.reshape(-1, 28, 28)

    print('Dataset size:', images.shape[0])
    print('Image shape:', images.shape[1:])
    
    ## Aumento de imágenes
    # Seleccionamos una imagen
    idx = 0
    img_arr = images[idx]
    img_pil = Image.fromarray(img_arr)

    # --- TRANSFORMACIONES ---
    transform_list = {
        'original': transforms.Compose([transforms.ToTensor()]),
        'rotation_30': transforms.Compose([transforms.RandomRotation((30,30)), transforms.ToTensor()]),
        'translation_scale': transforms.Compose([
            transforms.RandomAffine(degrees=0, translate=(0.2,0.2), scale=(0.7,1.3)), transforms.ToTensor()
        ]),
        'random_resized_crop': transforms.Compose([transforms.RandomResizedCrop(28, scale=(0.5,1.0)), transforms.ToTensor()]),
        'invert_colors': transforms.Compose([
            transforms.Lambda(lambda x: Image.fromarray(255 - np.array(x))), transforms.ToTensor()
        ]),
        'add_noise': transforms.Compose([
            transforms.ToTensor(),
            transforms.Lambda(lambda t: torch.clamp(t + 0.2*torch.randn_like(t), 0.0, 1.0))
        ]),
        'random_crop_flip': transforms.Compose([
            transforms.RandomCrop(24), transforms.Resize(28),
            transforms.RandomHorizontalFlip(p=1.0), transforms.ToTensor()
        ])
    }

    ## Visualizar todas las tranformaciones
    n = len(transform_list)
    fig, axs = plt.subplots(1,n, figsize = (3*n,3))

    for ax, (name, tr) in zip(axs, transform_list.items()):
        out = tr(img_pil)
        if isinstance (out, torch.Tensor):
            arr = out.squeeze().numpy()
        else: 
            arr = np.array(out)
        ax.imshow(arr,cmap = 'gray')
        ax.set_title(name)
        ax.axis('off')
    plt.tight_layout()
    plt.show
    
    # --- DATASETS Y DATALOADERS ---
    #Dataset personalizado
    class SignMNISTDataset(Dataset):
        def __init__(self, images, labels, transform=None):
            self.images = images
            self.labels = labels
            self.transform = transform

        def __len__(self):
            return len(self.images)

        def __getitem__(self, idx):
            img = Image.fromarray(self.images[idx])
            if self.transform:
                img = self.transform(img)
            else:
                img = transforms.ToTensor()(img)
            label = int(self.labels[idx])
            return img, label
        
    # Normalización para grayscale
    base_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    full_dataset = SignMNISTDataset(images, labels, transform=base_transform)

    #División 80/20 entre entrenamiento y validación
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    # DataLoaders
    batch_size = 32
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    print('Train batches:', len(train_loader))
    print('Val batches:', len(val_loader))

    ## Definir la CNN
    # Arquitectura sencilla:
    # - Conv(3 -> 16) + ReLU + MaxPool
    # - Conv(16 -> 32) + ReLU + MaxPool
    # - FC -> ReLU -> FC out

    class SimpleCNN(nn.Module):
        def __init__(self, in_channels = 1, num_classes=26, ks1 =3, ks2 = 3,
                    stride1=1, stride2=1, padding1=1, padding2=1,
                    pool_kernel=2, pool_stride=2):
            super().__init__()
            self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=ks1, stride=stride1, padding=padding1)
            self.conv2 = nn.Conv2d(32, 64, kernel_size=ks2, stride=stride2, padding=padding2)
            self.pool = nn.MaxPool2d(kernel_size=pool_kernel, stride=pool_stride)
        
            # calcular tamaño final
            def out_size(sz, k, s, p): return (sz + 2*p - k)//s + 1
            s1 = out_size(28, ks1, stride1, padding1)
            s1p = s1 // pool_stride
            s2 = out_size(s1p, ks2, stride2, padding2)
            s2p = s2 // pool_stride
            flattened = 64 * s2p * s2p

            self.fc1 = nn.Linear(flattened, 128)
            self.fc2 = nn.Linear(128, num_classes)

        def forward(self,x):
            x = F.relu(self.conv1(x))
            x = self.pool(x)
            x = F.relu(self.conv2(x))
            x = self.pool(x)
            x = x.view(x.size(0), -1)
            x = F.relu(self.fc1(x))
            x = self.fc2(x)
            return x
        
    model = SimpleCNN(ks1=5, ks2=5, padding1=1, padding2=1)
    print(model)

    ## Entrenamiento y validación 
    def train_and_validate(model, train_loader, val_loader, device, epochs=5, lr=1e-3):
        model = model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(1, epochs + 1):
            # Entrenamiento
            model.train()
            running_loss, correct, total = 0, 0, 0
            for imgs, labels in train_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * imgs.size(0)
                correct += (outputs.argmax(1) == labels).sum().item()
                total += labels.size(0)
            train_loss = running_loss / total
            train_acc = correct / total

            # Validación
            model.eval()
            val_loss, correct, total = 0, 0, 0
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    outputs = model(imgs)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item() * imgs.size(0)
                    correct += (outputs.argmax(1) == labels).sum().item()
                    total += labels.size(0)
            val_loss /= total
            val_acc = correct / total

            print(f"Epoch {epoch}/{epochs} — "
                    f"Train loss: {train_loss:.4f}, acc: {train_acc:.4f} | "
                    f"Val loss: {val_loss:.4f}, acc: {val_acc:.4f}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')   
    model = SimpleCNN(ks1=5, ks2=5, padding1=1, padding2=1)
    train_and_validate(model, train_loader, val_loader, device, epochs=5)
    
    # Guardar el modelo entrenado 
    torch.save(model.state_dict(), 'cnn_sign_mnist.pth')
    print("Modelo guardado como cnn_sign_mnist.pth")
