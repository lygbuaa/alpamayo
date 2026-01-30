# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# End-to-end example script for the inference pipeline:
# This script loads a dataset, runs inference, and computes the minADE.
# It can be used to test the inference pipeline.

import sys, os
import pickle
import torch
import numpy as np
from PIL import Image

from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
from alpamayo_r1.load_physical_aiavdataset import load_physical_aiavdataset
from alpamayo_r1 import helper


file_name = "/home/hugoliu/alabama/hugo/github/alpamayo/src/alpamayo_r1/dataset/aiav_clip_030c760c-ae38-49aa-9ad8-f5650a545d26.pkl"
data = None
print(f"loading data from {file_name}.")
with open(file_name, "rb") as f:
    data = pickle.load(f)

for k, v in data.items():
    print(f"{k}: {v.shape if isinstance(v, torch.Tensor) else v}, {v.dtype if isinstance(v, torch.Tensor) else None}")

image_frames = data['image_frames']
for i in range(4):      # 第一维度
    for j in range(4):  # 第二维度
        # 获取单张图片 [3, 1080, 1920]
        img_tensor = image_frames[i, j]  # shape: [3, 1080, 1920]
        
        # PyTorch 是 CHW 格式，PIL 需要 HWC 格式
        img_array = img_tensor.permute(1, 2, 0).cpu().numpy()  # [1080, 1920, 3]
        
        # 创建 PIL 图像并保存
        img = Image.fromarray(img_array)
        img.save(f'image_{i}_{j}.png')

sys.exit(0)

