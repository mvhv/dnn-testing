import lightning
import torch
import torchvision

from matplotlib import pyplot as plt
# from torch import nn

from lightning.pytorch.loggers import TensorBoardLogger

from models.auto_encoder import AutoEncoder
from models.basic_cnn import BasicCnn


def main():
    model = AutoEncoder()
    logger = TensorBoardLogger("tb_logs", name="asdf")
    trainer = lightning.Trainer(logger=logger)

    import os

    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(0.5, 0.5)
    ])

    dataset = torchvision.datasets.MNIST(os.getcwd(), train=True, download=True, transform=transform)

    sample  = dataset[0]
    plt.imshow(sample[0].squeeze())
    plt.show()
    # breakpoint()
    #train (55,000 images), val split (5,000 images)
    mnist_train, mnist_val = torch.utils.data.random_split(dataset, [55000, 5000])

    mnist_train = torch.utils.data.DataLoader(mnist_train, batch_size=64, num_workers=0)
    mnist_val = torch.utils.data.DataLoader(mnist_val, batch_size=64, num_workers=0)


    trainer.fit(model, mnist_train, mnist_val)

if __name__ == "__main__":
    main()