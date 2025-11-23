import onnx
import onnxruntime as ort
import onnx_ir as ir

from PIL import Image
import numpy as np
import torch

from matplotlib import pyplot as plt

from torchvision.models import resnet50
from torchvision.models.feature_extraction import get_graph_node_names
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision.models.detection.mask_rcnn import MaskRCNN
from torchvision.models.detection.backbone_utils import LastLevelMaxPool
from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork
from torchvision.transforms.functional import pil_to_tensor
from torchvision.transforms.functional import normalize

class Resnet50WithFPN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # Get a resnet50 backbone
        m = resnet50()
        # Extract 4 main layers (note: MaskRCNN needs this particular name
        # mapping for return nodes)
        self.body = create_feature_extractor(
            m, return_nodes={f'layer{k}': str(v)
                             for v, k in enumerate([1, 2, 3, 4])})
        # Dry run to get number of channels for FPN
        inp = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            out = self.body(inp)
        in_channels_list = [o.shape[1] for o in out.values()]
        # Build FPN
        self.out_channels = 256
        self.fpn = FeaturePyramidNetwork(
            in_channels_list, out_channels=self.out_channels,
            extra_blocks=LastLevelMaxPool())

    def forward(self, x):
        x = self.body(x)
        x = self.fpn(x)
        return x

import datetime
def now():
    

    return datetime.datetime.now()

def main():
    # m = resnet50()

    image = Image.open(r"C:\Users\wyatt\OneDrive\Pictures\leonardo_dogvinci.png")
    image = image.resize((400, 400))
    # image.show()
    # image = Image.open(r"C:\Users\wyatt\OneDrive\Pictures\61ePZWPYn1L._AC_SL1200_.jpg")
    tensor = pil_to_tensor(image).unsqueeze(0) / 255.
    normed_tensor = normalize(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    print(f"{tensor.dtype=}")


    start = now()


    model = Resnet50WithFPN()
    print(f"setup: {now() - start}")
    # model = MaskRCNN(Resnet50WithFPN(), num_classes=91)
    model.eval()

    last = now()
    print(f"eval ready: {last - start}")


    for i in range(10):
        res = model(normed_tensor)
        this = now()
        print(f"iter [{i}]: {this - last}")
        last = this


    # print(res)


if __name__ == "__main__":
    main()
