
from typing import Any, Callable, Dict, List, Optional, Union, Tuple
import os
import cv2
import numpy as np 
import torch
from collections import OrderedDict
import copy 
from PIL import Image
from torchvision import transforms

# Thư viện InsightFace & Diffusers
from insightface.app import FaceAnalysis 
from insightface.utils import face_align
from diffusers.pipelines.stable_diffusion import StableDiffusionPipeline
from transformers import CLIPVisionModelWithProjection

# Thư viện tùy chỉnh bám sát paper DynamicID
from attention import SAAProcessor
from functions import ProjPlusModel
from ResEmoteNet import ResEmoteNet

DEFAULT_CLIP_REPO = "openai/clip-vit-large-patch14" 

class DynamicIDStableDiffusionPipeline(StableDiffusionPipeline):
    
    def load_DynamicID(self, pretrained_model_path, IMR_path=None, SAA_path=None, torch_dtype=None, device=None):
        dtype = torch_dtype if torch_dtype is not None else self.dtype
        device = device if device is not None else self.device
        
        if not hasattr(self, 'face_analysis'):
            model_root = os.getcwd()
            self.face_analysis = FaceAnalysis(name='antelopev2', root=model_root, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
            self.face_analysis.prepare(ctx_id=0, det_size=(640, 640))
            
        self.image_encoder = CLIPVisionModelWithProjection.from_pretrained(DEFAULT_CLIP_REPO).to(device, dtype=dtype)

        # Khởi tạo EmoNet một lần duy nhất để tối ưu tốc độ [cite: 407]
        if not hasattr(self, 'emo_net'):
            self.emo_net = ResEmoteNet().to(device, dtype=dtype)

        if SAA_path:
            state_dict = torch.load(SAA_path, map_location="cpu")
            self.image_proj_model = ProjPlusModel(cross_attention_dim=768, id_embeddings_dim=512, num_tokens=16).to(device, dtype=dtype)
            self.image_proj_model.load_state_dict({k: v for k, v in state_dict.items() if k.startswith('proj.') or k.startswith('perceiver_resampler.')}, strict=False)
            
            ip_adapter_processors = copy.deepcopy(self.unet.attn_processors)
            for layer_name in self.unet.attn_processors.keys():
                if layer_name.endswith("attn2.processor"):
                    attn_processor = SAAProcessor(hidden_size=self.unet.config.cross_attention_dim, cross_attention_dim=None, num_tokens=16).to(device, dtype=dtype)
                    weights = OrderedDict({k[len(layer_name)+1:]: v for k, v in state_dict.items() if k.startswith(layer_name)})
                    if weights:
                         attn_processor.load_state_dict(weights, strict=False) 
                         ip_adapter_processors[layer_name] = attn_processor
            self.unet.set_attn_processor(ip_adapter_processors) 

    @torch.no_grad()
    def get_cache_data(self, image):
        dtype = image.dtype
        device = image.device
        
        img_tensor = ((image[0].permute(1, 2, 0) * 0.5 + 0.5) * 255).cpu().numpy().astype(np.uint8)
        img_bgr = cv2.cvtColor(img_tensor, cv2.COLOR_RGB2BGR)
        faces = self.face_analysis.get(img_bgr)
        
        if len(faces) == 0:
            return torch.zeros((1, 16, 768), device=device, dtype=dtype), torch.zeros((1, 8), device=device, dtype=dtype), torch.zeros((1, 4), device=device, dtype=dtype), self.vae.encode(image).latent_dist.sample() * 0.18215
            
        face = faces[0]
        id_embeds = torch.from_numpy(face.normed_embedding).unsqueeze(0).to(device=device, dtype=dtype)
        image_embeds = self.image_proj_model(id_embeds)
        
        face_chip = face_align.norm_crop(img_bgr, landmark=face.kps, image_size=224)
        face_tensor = transforms.ToTensor()(cv2.cvtColor(face_chip, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device=device, dtype=dtype)
        
        # FIX: Sử dụng emo_net đã nạp sẵn và loại bỏ .float() để đồng bộ fp16
        emos = self.emo_net(face_tensor)
        
        bbox = torch.tensor(face.bbox, device=device, dtype=dtype).unsqueeze(0)
        latents = self.vae.encode(image).latent_dist.sample() * 0.18215
        
        return image_embeds, emos, bbox, latents
