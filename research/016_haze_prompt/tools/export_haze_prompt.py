import argparse
from pathlib import Path

import torch


def export_haze_prompt(input_path, output_path):
    checkpoint = torch.load(input_path, map_location='cpu')
    if 'params' in checkpoint:
        checkpoint = checkpoint['params']
    if 'module.embedding_prompt' in checkpoint:
        prompt = checkpoint['module.embedding_prompt']
    elif 'embedding_prompt' in checkpoint:
        prompt = checkpoint['embedding_prompt']
    else:
        raise KeyError(f'No embedding_prompt found in {input_path}.')
    if prompt.ndim != 3 or prompt.shape[0] != 2:
        raise ValueError(f'Expected a [2, context, width] prompt, got {tuple(prompt.shape)}.')

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prompt = prompt.cpu().half()
    torch.save({'module.embedding_prompt': prompt}, output_path)
    print(f'Exported {tuple(prompt.shape)} {prompt.dtype} prompt to {output_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export a CoA/CLIP-LiT-compatible haze_prompt.pth.')
    parser.add_argument('input', help='BasicSR net_g checkpoint or an existing prompt checkpoint.')
    parser.add_argument('output', help='Destination haze_prompt.pth.')
    args = parser.parse_args()
    export_haze_prompt(args.input, args.output)
