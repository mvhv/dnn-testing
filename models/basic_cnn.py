import torch
import lightning
from torch import nn

class BasicCnn(lightning.LightningModule):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential([
            nn.Conv2d(1, 12, kernel_size=5),
            nn.ReLU6(),
            nn.Conv2d(12, 36, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(0.25),
            nn.Linear(9216, 128), # no idea how we got to 9216
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10),
            # nn.LogSoftmax(dim=1)
        ])

    def forward(self, x):
        activations = self.network(x)
        return nn.functional.log_softmax(activations, dim=1)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-3)

    def training_step(self, train_batch, batch_idx):
        x, labels = train_batch
        pred = self.network(x)
        # one_hot_labels = nn.function.one_hot(labels, num_classes=10)
        # loss = nn.functional.cross_entropy(pred, one_hot_labels)
        loss = nn.functional.cross_entropy(pred, labels)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, val_batch, batch_idx):
        x, labels = val_batch
        pred = self.network(x)
        # one_hot_labels = nn.function.one_hot(labels, num_classes=10)
        # loss = nn.functional.mse_loss(pred, x)
        # loss = nn.functional.cross_entropy(pred, one_hot_labels)
        loss = nn.functional.cross_entropy(pred, labels)
        self.log("val_loss", loss)