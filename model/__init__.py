from .vgg import VGGFCN
from .bisenet_v2 import BiSeNetV2

model_factory = {'VGG': VGGFCN,
                 'BiseNet': BiSeNetV2}
