#File/Folder        #Purpose                                                   |
#------------------# --------------------------------------------------------- |
# `data/`            | MNIST dataset will be downloaded automatically here.      |
# `outputs/`         | Generated digit images (PNG files) will be saved here.    |
# `saved_models/`    | Stores trained Generator model (`.pth` file).             |
# `models.py`        | Contains Generator and Discriminator classes.             |
# `train.py`         | Trains the GAN.                                           |
# `generate.py`      | Uses the trained Generator to create new digits.          |
# `utils.py`         | Helper functions (saving images, etc.).                   |
# `requirements.txt` | List of Python libraries used.                            |
# `README.md`        | Project documentation.                                    |
# `.gitignore`       | Prevents unnecessary files from being uploaded to GitHub. |

import torch
import torch.nn as nn


class Generator(nn.Module): #"Generator is a Neural Network.
    def __init__(self): 
        super().__init__() #So we must initialize the parent class. nn.module
        self.model = nn.Sequential(

            nn.Linear(100, 256),
            nn.ReLU(),

            nn.Linear(256, 512),
            nn.ReLU(),#ReLU adds non-linearity o learn complex image patterns.

            nn.Linear(512, 784),
            nn.Tanh() #-1 to +1
    

)
    def forward(self, x):

        return self.model(x)

class Discriminator(nn.Module):

    def __init__(self):

        super().__init__()

        self.model = nn.Sequential(

            nn.Linear(784,512),
            nn.LeakyReLU(0.2),

            nn.Linear(512,256),
            nn.LeakyReLU(0.2),

            nn.Linear(256,1),
            nn.Sigmoid()

        )

    def forward(self,x):

        return self.model(x)

     