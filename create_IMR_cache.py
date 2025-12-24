
import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from accelerate import Accelerator
import tqdm
import argparse
from pipeline import DynamicIDStableDiffusionPipeline

class CustomDataset(Dataset):
    def __init__(self, data_json_file, data_root_path, resolution):
        self.data_root = data_root_path
        with open(data_json_file, 'r') as f:
            self.data = json.load(f)
        self.resolution = resolution
        self.transform = transforms.Compose([
            transforms.Resize(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        
        # <<< FIX: Đảm bảo dùng đúng key 'image_file' >>>
        img_key = 'image_file' if 'image_file' in item else 'image'
        image_path = os.path.join(self.data_root, item[img_key]) 

        try:
            image = Image.open(image_path).convert("RGB")
            pixel_values = self.transform(image)
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            pixel_values = torch.zeros((3, self.resolution, self.resolution), dtype=torch.float32)
            
        return {
            "pixel_values": pixel_values,
            "path": item[img_key] 
        }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_json_file", type=str, required=True)
    parser.add_argument("--data_root_path", type=str, required=True)
    parser.add_argument("--base_model_path", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--image_encoder_path", type=str, required=True)
    parser.add_argument("--saa_model_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--mixed_precision", type=str, default="fp16")
    parser.add_argument("--batch_size", type=int, default=1)
    args = parser.parse_args()

    accelerator = Accelerator(mixed_precision=args.mixed_precision)

    train_dataset = CustomDataset(args.data_json_file, args.data_root_path, args.resolution)
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    pipe = DynamicIDStableDiffusionPipeline.from_pretrained(
        args.base_model_path, 
        torch_dtype=torch.float16,
        safety_checker=None
    )
    
    pipe.load_DynamicID(
        args.base_model_path, 
        IMR_path=None, 
        SAA_path=args.saa_model_path,
        device=str(accelerator.device)
    ) 
    
    pipe.unet.to(accelerator.device)
    pipe.image_encoder.to(accelerator.device)
    pipe.image_proj_model.to(accelerator.device)
    pipe.vae.to(accelerator.device)

    pipe.unet, train_dataloader = accelerator.prepare(pipe.unet, train_dataloader)

    if accelerator.is_main_process:
        if not os.path.exists(args.output_dir):
            os.makedirs(args.output_dir)

    for step, batch in enumerate(tqdm.tqdm(train_dataloader, desc="Caching Features")):
        if accelerator.is_main_process:
            pixel_values = batch['pixel_values'].to(accelerator.device, dtype=torch.float16)
            
            image_embeds, emos, bboxes, latents = pipe.get_cache_data(pixel_values)
            
            # Lưu file cache .pt
            clean_name = batch['path'][0].replace("/", "_").rsplit('.', 1)[0] + ".pt"
            filename = os.path.join(args.output_dir, clean_name)
            
            torch.save({
                'image_embeds': image_embeds.cpu().squeeze(0),
                'emos': emos.cpu().squeeze(0),
                'bboxes': bboxes.cpu().squeeze(0),
                'latents': latents.cpu().squeeze(0)
            }, filename)
            
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        print(f"\n🎉 Hoàn tất! Đã lưu {len(os.listdir(args.output_dir))} files vào {args.output_dir}")

if __name__ == "__main__":
    main()
