import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from diffusers import UNet2DConditionModel
from model import IMR, KeyPointEncoder
from attention import Consistent_IPAttProcessor, Consistent_AttProcessor
import itertools
import random
import argparse

class MyDataset(torch.utils.data.Dataset):
    def __init__(self, root_path='./dataset/'):
        super().__init__()
        self.token_p = os.path.join(root_path, 'cache')
        if not os.path.exists(self.token_p):
            os.makedirs(self.token_p, exist_ok=True)
        self.files = sorted([f for f in os.listdir(self.token_p) if f.endswith('.pt')])

    def __getitem__(self, idx):
        if not self.files: # Tránh lỗi nếu folder rỗng
            return {'src_tok': torch.zeros((16, 768)), 'tgt_tok': torch.zeros((16, 768))}
        src_f = random.choice(self.files)
        tgt_f = random.choice(self.files)
        # Load và chỉ lấy 768 chiều đầu
        src_tok = torch.load(os.path.join(self.token_p, src_f), map_location='cpu')['image_embeds'][:, :768]
        tgt_tok = torch.load(os.path.join(self.token_p, tgt_f), map_location='cpu')['image_embeds'][:, :768]
        return {'src_tok': src_tok, 'tgt_tok': tgt_tok}
    def __len__(self): return 100

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./models/save_model")
    parser.add_argument("--mixed_precision", type=str, default="fp16")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    args = parser.parse_args()

    # Khởi tạo Accelerator
    accelerator = Accelerator(mixed_precision=args.mixed_precision)
    device = accelerator.device

    # Load mô hình (Giữ ở Float32 mặc định, Accelerator sẽ tự cast khi cần)
    unet = UNet2DConditionModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="unet").to(device)
    imr = IMR().to(device)
    
    # Thiết lập Attention
    procs = {n: (Consistent_AttProcessor(unet.config.cross_attention_dim) if n.endswith("attn1.processor") 
             else Consistent_IPAttProcessor(unet.config.cross_attention_dim)).to(device) 
             for n in unet.attn_processors.keys()}
    unet.set_attn_processor(procs)

    # Optimizer
    opt = torch.optim.AdamW(imr.parameters(), lr=args.learning_rate)
    dl = torch.utils.data.DataLoader(MyDataset(), batch_size=args.batch_size, shuffle=True)
    
    # Chuẩn bị qua Accelerator
    imr, opt, dl = accelerator.prepare(imr, opt, dl)

    print("🚀 BẮT ĐẦU HUẤN LUYỆN IMR (SỬA LỖI DTYPE FP16)...")
    imr.train()
    for epoch in range(50):
        for batch in dl:
            # Sử dụng autocast để tự động quản lý Mixed Precision cho forward pass
            with accelerator.autocast():
                # Tạo dummy features 3D [B, 1, 768]
                d_feat = torch.randn(batch['src_tok'].shape[0], 1, 768, device=device)
                
                # Forward pass
                pred_tokens = imr(batch['src_tok'], d_feat, d_feat, d_feat, d_feat)
                
                # ÉP LOSS VỀ FLOAT32 ĐỂ BACKWARD KHÔNG LỖI (CỰC KỲ QUAN TRỌNG)
                loss = F.mse_loss(pred_tokens.float(), batch['tgt_tok'].to(device).float())
            
            accelerator.backward(loss)
            opt.step()
            opt.zero_grad()
            
        print(f"Epoch {epoch} | Loss: {loss.item():.6f}")
        
        if (epoch+1) % 10 == 0:
            unwrapped_imr = accelerator.unwrap_model(imr)
            torch.save(unwrapped_imr.state_dict(), f"{args.output_dir}/IMR_final.bin")

if __name__ == "__main__": main()
