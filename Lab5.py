import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
from pyod.models.pca import PCA
from pyod.models.kpca import KPCA
from pyod.utils.utility import standardizer
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
import torch.nn.functional as F
#Ex1

#1.1
data=np.random.multivariate_normal(
[5, 10, 2],
[[3, 2, 2], [2, 10, 1], [2, 1, 2]],
    size=500
)

x, y, z = data[:,0], data[:,1], data[:,2]
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(x, y, z, s=20, alpha=0.6)
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
plt.show()

#1.2
data_centered=data-np.mean(data,axis=0)
C=np.cov(data_centered, rowvar=False)
eigvals,eigvecs=np.linalg.eig(C)

idx=np.argsort(eigvals)[::-1]
eigvals_sorted=eigvals[idx]

explained_variance=eigvals_sorted/np.sum(eigvals_sorted)
cumulative_variance=np.cumsum(explained_variance)

plt.figure(figsize=(8, 6))

plt.bar(range(1,4),explained_variance,label="Individual Variance")
plt.step(range(1,4),cumulative_variance,where="mid",label="Cumulative Variance",c='red')
plt.xticks([1, 2, 3])
plt.xlabel("Principal Component")
plt.ylabel("Explained Variance")
plt.title("PCA Explained Variance")
plt.legend()
plt.grid(True)
plt.show()

#1.3
Z=data_centered @ eigvecs[:,idx]
contamination=0.1

pc3=Z[:,2]
pc3_centered=pc3-np.mean(pc3)
abs_pc3=np.abs(pc3_centered)

threshold_pc3=np.quantile(abs_pc3,1-contamination)
labels_pc3=abs_pc3>threshold_pc3

fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(data_centered[:,0],
           data_centered[:,1],
           data_centered[:,2],
           c=labels_pc3,
           cmap="coolwarm",
           s=20)
ax.set_xlabel("X1 (original)")
ax.set_ylabel("X2 (original)")
ax.set_zlabel("X3 (original)")
ax.set_title("Original Data with Anomalies Highlighted (PC3-based)")
plt.show()

pc2=Z[:,1]
pc2_centered=pc2-np.mean(pc2)
abs_pc2=np.abs(pc2_centered)

threshold_pc2=np.quantile(abs_pc2,1-contamination)
labels_pc2=abs_pc2>threshold_pc2

fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(data_centered[:,0],
           data_centered[:,1],
           data_centered[:,2],
           c=labels_pc2,
           cmap="coolwarm",
           s=20)
ax.set_xlabel("X1 (original)")
ax.set_ylabel("X2 (original)")
ax.set_zlabel("X3 (original)")
ax.set_title("Original Data with Anomalies Highlighted (PC2-based)")
plt.show()

#1.4
mu=np.mean(Z,axis=0)
sigma=np.std(Z,axis=0)

Z_norm=(Z-mu)/sigma
dist=np.sum(Z_norm**2,axis=1)

threshold_dist=np.quantile(dist,1-contamination)
labels_dist=dist>threshold_dist

fig=plt.figure(figsize=(8,6))
ax=fig.add_subplot(111, projection='3d')
ax.scatter(
    data_centered[:, 0],
    data_centered[:, 1],
    data_centered[:, 2],
    c=labels_dist,
    cmap="coolwarm",
    s=20
)
ax.set_xlabel("X1 (original)")
ax.set_ylabel("X2 (original)")
ax.set_zlabel("X3 (original)")
ax.set_title("Original Data with Anomalies (Normalized PCA Distance)")
plt.show()

#Ex2
#2.1
data=loadmat("shuttle 1.mat")

X=data["X"]
y=data["y"].ravel()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    train_size=0.6,
    stratify=y
)
X_train, X_test = standardizer(X_train, X_test)

contamination = np.mean(y_train)
print('True contamination of data: ',contamination)

pca = PCA(contamination=contamination)
pca.fit(X_train)

explained_variance=pca.explained_variance_
cumulative_variance=np.cumsum(explained_variance)

plt.figure(figsize=(8, 6))
plt.bar(
    range(1, len(explained_variance) + 1),
    explained_variance,
    label="Individual Variance"
)
plt.step(
    range(1, len(explained_variance) + 1),
    cumulative_variance,
    where="mid",
    label="Cumulative Variance",
    color="red"
)

plt.xlabel("Principal Component")
plt.ylabel("Explained Variance")
plt.title("PCA Explained Variance (Shuttle Dataset)")
plt.legend()
plt.grid(True)
plt.show()

#2.2
y_train_pred_pca=pca.predict(X_train)
y_test_pred_pca=pca.predict(X_test)

print("PCA Train Balanced Accuracy:",
      balanced_accuracy_score(y_train, y_train_pred_pca))

print("PCA Test Balanced Accuracy:",
      balanced_accuracy_score(y_test, y_test_pred_pca))


print('KPCA crashes my pc so I commented out the code')

'''kpca=KPCA(
    contamination=contamination,
    n_components=10,
    kernel="rbf"
)
kpca.fit(X_train)

y_train_pred_kpca=kpca.predict(X_train)
y_test_pred_kpca=kpca.predict(X_test)

print("KPCA Train Balanced Accuracy:",
      balanced_accuracy_score(y_train,y_train_pred_kpca))

print("KPCA Test Balanced Accuracy:",
      balanced_accuracy_score(y_test,y_test_pred_kpca))'''

#Ex3
data=loadmat("shuttle 1.mat")
X=data["X"].astype(np.float32)
y=data["y"].ravel().astype(int)
X_train, X_test, y_train, y_test=train_test_split(
    X,
    y,
    test_size=0.5,
    stratify=y,
)
X_min=X_train.min(axis=0)
X_max=X_train.max(axis=0)

X_train=(X_train-X_min)/(X_max-X_min+1e-8)
X_test=(X_test-X_min)/(X_max-X_min+1e-8)

class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.encoder=nn.Sequential(
            nn.Linear(input_dim, 8),
            nn.ReLU(),
            nn.Linear(8, 5),
            nn.ReLU(),
            nn.Linear(5, 3),
            nn.ReLU()
        )

        self.decoder=nn.Sequential(
            nn.Linear(3, 5),
            nn.ReLU(),
            nn.Linear(5, 8),
            nn.ReLU(),
            nn.Linear(8, input_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        z=self.encoder(x)
        return self.decoder(z)

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
print('Device: ',device)

model=Autoencoder(input_dim=X_train.shape[1]).to(device)
criterion=nn.MSELoss()
optimizer=torch.optim.Adam(model.parameters())

batch_size=1024

train_loader=DataLoader(
    TensorDataset(torch.tensor(X_train), torch.tensor(X_train)),
    batch_size=batch_size,
    shuffle=True
)

test_loader=DataLoader(
    TensorDataset(torch.tensor(X_test), torch.tensor(X_test)),
    batch_size=batch_size,
    shuffle=False
)

num_epochs=100
train_losses=[]
val_losses=[]

for epoch in range(num_epochs):
    model.train()
    train_loss=0.0

    for x, _ in train_loader:
        x=x.to(device)

        optimizer.zero_grad()
        recon=model(x)
        loss=criterion(recon, x)
        loss.backward()
        optimizer.step()

        train_loss+=loss.item()*x.size(0)

    train_loss/=len(train_loader.dataset)
    train_losses.append(train_loss)

    #Validation
    model.eval()
    val_loss=0.0
    with torch.no_grad():
        for x, _ in test_loader:
            x=x.to(device)
            recon=model(x)
            loss=criterion(recon,x)
            val_loss+=loss.item()*x.size(0)

    val_loss/=len(test_loader.dataset)
    val_losses.append(val_loss)

    if epoch%10==0:
        print(f"Epoch {epoch} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

plt.figure(figsize=(8,6))
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.grid(True)
plt.show()

model.eval()

with torch.no_grad():
    X_train_tensor=torch.tensor(X_train).to(device)
    X_test_tensor=torch.tensor(X_test).to(device)

    X_train_rec=model(X_train_tensor).cpu().numpy()
    X_test_rec=model(X_test_tensor).cpu().numpy()

train_errors=np.mean((X_train-X_train_rec)**2,axis=1)
test_errors=np.mean((X_test-X_test_rec)**2,axis=1)

contamination=np.mean(y_train)
threshold=np.quantile(train_errors, 1 - contamination)

y_train_pred=train_errors>threshold
y_test_pred=test_errors>threshold

print("Autoencoder Train Balanced Accuracy:",
      balanced_accuracy_score(y_train,y_train_pred))

print("Autoencoder Test Balanced Accuracy:",
      balanced_accuracy_score(y_test,y_test_pred))

#Ex4
transform = transforms.ToTensor()

train_dataset=datasets.MNIST(
    root="./data", train=True, download=True, transform=transform
)
test_dataset=datasets.MNIST(
    root="./data", train=False, download=True, transform=transform
)

X_train=train_dataset.data.float()/255.0
X_test=test_dataset.data.float()/255.0

X_train=X_train.unsqueeze(1)
X_test=X_test.unsqueeze(1)

noise_factor = 0.35

X_train_noisy=torch.clamp(
    X_train+noise_factor*torch.randn_like(X_train),0.0,1.0
)
X_test_noisy=torch.clamp(
    X_test+noise_factor*torch.randn_like(X_test),0.0,1.0
)

class ConvAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder=nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 4, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )

        self.decoder=nn.Sequential(
            nn.ConvTranspose2d(4, 8, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(8, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        z=self.encoder(x)
        return self.decoder(z)

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

model=ConvAutoencoder().to(device)
optimizer=torch.optim.Adam(model.parameters())
criterion=nn.MSELoss()

batch_size=64
epochs=10

train_loader=DataLoader(
    TensorDataset(X_train, X_train),
    batch_size=batch_size,
    shuffle=True
)

for epoch in range(epochs):
    model.train()
    total_loss = 0.0

    for x, _ in train_loader:
        x=x.to(device)

        optimizer.zero_grad()
        recon=model(x)
        loss=criterion(recon, x)
        loss.backward()
        optimizer.step()

        total_loss+=loss.item()*x.size(0)

    total_loss /= len(train_loader.dataset)
    print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss:.6f}")

model.eval()
with torch.no_grad():
    train_recon=model(X_train.to(device)).cpu()
    test_recon_clean=model(X_test.to(device)).cpu()
    test_recon_noisy=model(X_test_noisy.to(device)).cpu()

train_errors=torch.mean((train_recon-X_train)**2,dim=(1,2,3))

threshold=train_errors.mean()+train_errors.std()

test_errors_clean=torch.mean((test_recon_clean - X_test) ** 2, dim=(1,2,3))
test_errors_noisy=torch.mean((test_recon_noisy - X_test) ** 2, dim=(1,2,3))

pred_clean=test_errors_clean>threshold
pred_noisy=test_errors_noisy>threshold

acc_clean=1-pred_clean.float().mean().item()
acc_noisy=pred_noisy.float().mean().item()

print("Accuracy on clean test images:",acc_clean)
print("Accuracy on noisy test images:",acc_noisy)

def plot_results(orig, noisy, recon_orig, recon_noisy, n=5):
    plt.figure(figsize=(10,8))
    for i in range(n):
        plt.subplot(4, n, i + 1)
        plt.imshow(orig[i, 0], cmap="gray")
        plt.axis("off")

        plt.subplot(4, n, i + 1 + n)
        plt.imshow(noisy[i, 0], cmap="gray")
        plt.axis("off")

        plt.subplot(4, n, i + 1 + 2*n)
        plt.imshow(recon_orig[i, 0], cmap="gray")
        plt.axis("off")

        plt.subplot(4, n, i + 1 + 3*n)
        plt.imshow(recon_noisy[i, 0], cmap="gray")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

plot_results(
    X_test[:5],
    X_test_noisy[:5],
    test_recon_clean[:5],
    test_recon_noisy[:5]
)

model_dae=ConvAutoencoder().to(device)
optimizer=torch.optim.Adam(model_dae.parameters())

dae_loader=DataLoader(
    TensorDataset(X_train_noisy,X_train),
    batch_size=batch_size,
    shuffle=True
)

for epoch in range(epochs):
    model_dae.train()
    loss_sum=0.0

    for noisy, clean in dae_loader:
        noisy,clean=noisy.to(device),clean.to(device)

        optimizer.zero_grad()
        recon=model_dae(noisy)
        loss=criterion(recon, clean)
        loss.backward()
        optimizer.step()

        loss_sum+=loss.item()*noisy.size(0)

    print(f"[DAE] Epoch {epoch+1}/{epochs} - Loss: {loss_sum/len(dae_loader.dataset):.6f}")

model_dae.eval()
with torch.no_grad():
    dae_recon_clean=model_dae(X_test.to(device)).cpu()
    dae_recon_noisy=model_dae(X_test_noisy.to(device)).cpu()

plot_results(
    X_test[:5],
    X_test_noisy[:5],
    dae_recon_clean[:5],
    dae_recon_noisy[:5]
)
