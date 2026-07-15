import torch  #Load model, create random noise
import matplotlib.pyplot as plt
from torchvision.utils import save_image

from models import Generator


# -------------------------
# Load Generator
# -------------------------

generator = Generator()

generator.load_state_dict( #put those learned weights back inside genearator to save the weights
    

    torch.load("saved_models/generator.pth")
)

generator.eval() #But professional code always includes them because future models often use Dropout or BatchNorm.


# -------------------------
# Generate Image
# -------------------------

with torch.no_grad():

    noise = torch.randn(1,100) #only 1 image 

    generated_image = generator(noise)

    generated_image = generated_image.view(1,1,28,28) #so here also 1, no of images*channels*width*height


# -------------------------
# Display Image
# -------------------------

image = generated_image.squeeze()

plt.imshow(image.numpy(), cmap="gray")

plt.title("Generated Digit")

plt.axis("off")

plt.show()


# -------------------------
# Save Image
# -------------------------

save_image(
    generated_image,
    "outputs/generated_digit.png",
    normalize=True
)

print("Image Generated Successfully!")

############
# # | Concept                   | One-Line Memory Trick                                                                                 |
# # | ------------------------- | ----------------------------------------------------------------------------------------------------- |
# # | **detach()**              | Cut the gradient flow so Generator doesn't learn.                                                     |
# # | **state_dict()**          | The learned weights (the model's "brain").                                                            |
# | **train()**               | Put the model in learning mode.                                                                       |
# | **eval()**                | Put the model in prediction/testing mode.                                                             |
# | **Training vs Inference** | Training = learn and update weights. Inference = only use the learned weights; don't update anything. |
