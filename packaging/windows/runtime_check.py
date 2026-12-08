"""File-based checks avoid PowerShell 5.1 native inline-code quote rewriting."""
from __future__ import annotations
import argparse
import struct
import sys


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--require-cuda', action='store_true')
    args = parser.parse_args(argv)
    if sys.version_info[:2] != (3, 11) or struct.calcsize('P') != 8:
        print('Python 3.11 x64 required; found '+sys.version, file=sys.stderr)
        return 1
    print('Python 3.11 x64 runtime verified')
    if args.require_cuda:
        import torch
        if not torch.cuda.is_available():
            print('CUDA GPU unavailable. Inspect the NVIDIA driver and PyTorch installation before Qwen.', file=sys.stderr)
            return 1
        print('CUDA GPU:', torch.cuda.get_device_name(0))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
