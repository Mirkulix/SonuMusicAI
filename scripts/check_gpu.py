import sys


def main() -> int:
    print("Python:", sys.version.replace("\n", " "))
    try:
        import torch

        print("Torch:", torch.__version__)
        print("CUDA verfügbar:", torch.cuda.is_available())
        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            print("GPU:", props.name)
            print("VRAM (GB):", round(props.total_memory / (1024**3), 2))
            print("CUDA runtime:", torch.version.cuda)
        return 0
    except Exception as e:
        print("Torch/CUDA Check fehlgeschlagen:", type(e).__name__, e)
        print("Hinweis: Für MusicGen brauchst du meist PyTorch + CUDA passend zu deinem NVIDIA-Treiber.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

