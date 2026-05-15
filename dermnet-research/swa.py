import torch
import glob
import os
import argparse

def average_checkpoints(checkpoint_paths, output_path):
    print(f"Averaging {len(checkpoint_paths)} checkpoints:")
    for path in checkpoint_paths:
        print(f" - {path}")

    # 1. Initialize with the first checkpoint
    first_ckpt = torch.load(checkpoint_paths[0], map_location='cpu')
    
    # Locate the model weights correctly
    possible_keys = ['model_state_dict', 'state_dict', 'model', 'network']
    state_key = None
    if isinstance(first_ckpt, dict):
        for k in possible_keys:
            if k in first_ckpt and isinstance(first_ckpt[k], dict):
                state_key = k
                break
    
    # Get a copy of the weights to start averaging
    source_dict = first_ckpt[state_key] if state_key else first_ckpt
    
    # IMPORTANT: Only grab keys that are actual Tensors
    avg_state_dict = {
        k: v.clone().float() 
        for k, v in source_dict.items() 
        if isinstance(v, torch.Tensor)
    }
    
    # 2. Add weights from remaining checkpoints
    for path in checkpoint_paths[1:]:
        ckpt = torch.load(path, map_location='cpu')
        current_source = ckpt[state_key] if state_key else ckpt
        
        for key in avg_state_dict.keys():
            if key in current_source:
                avg_state_dict[key] += current_source[key].float()
        
        del ckpt # Free memory immediately

    # 3. Final Division and Casting back to original precision
    num_ckpts = len(checkpoint_paths)
    for key in avg_state_dict.keys():
        # Use first_ckpt as the reference for the original dtype (usually float32)
        orig_dtype = source_dict[key].dtype
        avg_state_dict[key] = (avg_state_dict[key] / num_ckpts).to(orig_dtype)

    # 4. Reconstruct the full checkpoint file
    # We keep the metadata from the LAST checkpoint but replace the weights
    save_dict = first_ckpt.copy() if isinstance(first_ckpt, dict) else {}
    if state_key:
        save_dict[state_key] = avg_state_dict
    else:
        save_dict.update(avg_state_dict)
        
    save_dict['is_swa'] = True
    # Optional: Clear out optimizer states as they are invalid for SWA models
    if 'optimizer_state_dict' in save_dict:
        del save_dict['optimizer_state_dict']

    torch.save(save_dict, output_path)
    print(f"\nSaved averaged checkpoint to: {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Stochastic Weight Averaging for Checkpoints')
    parser.add_argument('--dir', type=str, default='checkpoints/convnextv2_large_phase3',
                        help='Directory containing the checkpoints')
    parser.add_argument('--output', type=str, default='checkpoints/convnextv2_large_phase3/swa_best.pt',
                        help='Path to save the averaged checkpoint')
    # Use glob to match files. E.g. 'epoch*.pt' or 'periodic_*.pt'
    parser.add_argument('--pattern', type=str, default='epoch*.pt',
                        help='Pattern to match checkpoint files to average')
    
    args = parser.parse_args()
    
    # Find all checkpoints matching the pattern
    search_pattern = os.path.join(args.dir, args.pattern)
    ckpts = glob.glob(search_pattern)
    
    # Filter out anything that isn't a file or doesn't end in .pt just in case
    ckpts = [c for c in ckpts if os.path.isfile(c) and c.endswith('.pt')]
    
    # Sort them so it's deterministic
    ckpts = sorted(ckpts)
    
    if len(ckpts) == 0:
        print(f"No checkpoints found matching {search_pattern}")
    elif len(ckpts) == 1:
        print("Only found 1 checkpoint, nothing to average.")
    else:
        # Exclude the output file if it happens to be in the list
        if args.output in ckpts:
            ckpts.remove(args.output)
        
        # We might also want to include best.pt if requested, or just specific epochs
        average_checkpoints(ckpts, args.output)
