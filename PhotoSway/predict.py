import logging
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from sharp.models import PredictorParams, create_predictor
from sharp.utils import io
from sharp.utils.gaussians import Gaussians3D, save_ply, unproject_gaussians

logging.basicConfig(level=logging.INFO)
torch.set_num_threads(6)
torch.set_grad_enabled(False)
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise RuntimeError("需要可用且支持 BF16 的 NVIDIA CUDA 显卡，请检查显卡驱动和 PyTorch 安装。")
device = torch.device("cuda")
image, _, focal = io.load_rgb(Path(sys.argv[2]))
height, width = image.shape[:2]

print("加载 SHARP", flush=True)
model = create_predictor(PredictorParams()).eval()
state = torch.load(sys.argv[1], map_location="cpu", mmap=True, weights_only=True)
model.load_state_dict(state, assign=True)
del state
model.to(device)
for name, module in model.named_modules():
    if name.endswith(".patch_encoder"):
        run_tiles = module.forward

        def predict_tiles(images, forward=run_tiles):
            batches = [forward(batch) for batch in images.split(5)]
            feature_maps = torch.cat([batch[0] for batch in batches])
            intermediates = {key: torch.cat([batch[1][key] for batch in batches])
                             for key in batches[0][1]}
            return feature_maps, intermediates

        module.forward = predict_tiles

resolution = 1536
rgb = torch.from_numpy(image.copy()).to(device=device, dtype=torch.float32)
rgb = F.interpolate(rgb.permute(2, 0, 1)[None] / 255.0, size=(resolution, resolution),
                    mode="bilinear", align_corners=True)
disparity = torch.tensor([focal / width], device=device, dtype=torch.float32)
print("重建 3D 高斯", flush=True)
with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
    predicted = model(rgb, disparity)
predicted = Gaussians3D(*(component.float() for component in predicted))
del model, rgb
torch.cuda.empty_cache()

intrinsics = torch.tensor([[focal * resolution / width, 0, resolution / 2, 0],
                           [0, focal * resolution / height, resolution / 2, 0],
                           [0, 0, 1, 0], [0, 0, 0, 1]], device=device, dtype=torch.float32)
print("将高斯参数转换到三维坐标", flush=True)
gaussians = unproject_gaussians(predicted, torch.eye(4, device=device), intrinsics,
                               (resolution, resolution))
if not all(torch.isfinite(component).all() for component in gaussians):
    raise ValueError("重建结果包含无效的高斯参数")
print("写入 3D 高斯场景", flush=True)
save_ply(gaussians, focal, (height, width), Path(sys.argv[3]))




