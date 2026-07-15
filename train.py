import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader

from models import Generator, Discriminator


# --------------------------------------------------
# Check PyTorch Version
# --------------------------------------------------

print("PyTorch Version :", torch.__version__)


# --------------------------------------------------
# Dataset
# --------------------------------------------------

transform = transforms.ToTensor()  # Image -> Tensor

dataset = datasets.MNIST(
    root="./data",
    train=True,
    transform=transform,
    download=True
)

dataloader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True
)

print("Total Batches :", len(dataloader))


# --------------------------------------------------
# Check One Batch
# --------------------------------------------------

for images, labels in dataloader:

    print(images.shape)  # 64 × 1 × 28 × 28

    print(labels.shape)

    break


# --------------------------------------------------
# Generator Testing
# --------------------------------------------------

generator = Generator()

noise = torch.randn(1,100)   # Random Noise

fake_image = generator(noise)

fake_image = fake_image.view(28,28)

plt.imshow(fake_image.detach().numpy(), cmap="gray")

plt.title("Generated Image (Before Training)")

plt.show()


# --------------------------------------------------
# Discriminator Testing
# --------------------------------------------------

discriminator = Discriminator()

random_image = torch.randn(1,784)

output = discriminator(random_image)

print(output)

print(output.shape)


# --------------------------------------------------
# Loss Function
# --------------------------------------------------

criterion = nn.BCELoss()


# --------------------------------------------------
# Optimizers
# --------------------------------------------------

g_optimizer = torch.optim.Adam(
    generator.parameters(),   # gives all Generator weights to Adam
    lr=0.0002
)

d_optimizer = torch.optim.Adam(
    discriminator.parameters(),
    lr=0.0002
)


# --------------------------------------------------
# Training Mode
# --------------------------------------------------

generator.train()
discriminator.train()


# --------------------------------------------------
# Training
# --------------------------------------------------

num_epochs = 50

for epoch in range(num_epochs):

    for real_images, _ in dataloader:

        batch_size = real_images.size(0)

        real_images = real_images.view(batch_size,784)


        # --------------------------
        # Train Discriminator
        # --------------------------

        real_outputs = discriminator(real_images)

        real_labels = torch.ones(batch_size,1)

        real_loss = criterion(real_outputs, real_labels)


        noise = torch.randn(batch_size,100)

        fake_images = generator(noise)

        fake_outputs = discriminator(fake_images.detach())  # stopped gradients from reaching Generator

        fake_labels = torch.zeros(batch_size,1)

        fake_loss = criterion(fake_outputs, fake_labels)


        d_loss = real_loss + fake_loss


        d_optimizer.zero_grad()   # remove old gradients

        d_loss.backward()         # calculate gradients

        d_optimizer.step()        # update weights


        # --------------------------
        # Train Generator
        # --------------------------

        noise = torch.randn(batch_size,100)

        fake_images = generator(noise)

        outputs = discriminator(fake_images)

        g_labels = torch.ones(batch_size,1)   # Generator wants fake images to be classified as REAL

        g_loss = criterion(outputs,g_labels)


        g_optimizer.zero_grad()

        g_loss.backward()

        g_optimizer.step()


    print(
        f"Epoch [{epoch+1}/{num_epochs}] "
        f"D Loss: {d_loss.item():.4f} "
        f"G Loss: {g_loss.item():.4f}"
    )


    # --------------------------
    # Save Generated Image
    # --------------------------

    if (epoch+1) % 10 == 0:

        with torch.no_grad():

            test_noise = torch.randn(1,100)

            generated_image = generator(test_noise)

            generated_image = generated_image.view(1,1,28,28)

            save_image(
                generated_image,
                f"outputs/epoch_{epoch+1}.png",
                normalize=True
            )


# --------------------------------------------------
# Save Models
# --------------------------------------------------

torch.save(
    generator.state_dict(),
    "saved_models/generator.pth"
)

torch.save(
    discriminator.state_dict(),
    "saved_models/discriminator.pth"
)

print("Training Completed Successfully!")

print("Generator Model Saved Successfully!")

print("Discriminator Model Saved Successfully!")

    
    




