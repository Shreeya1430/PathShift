"""Verify gated file access with HEAD requests. Never display or store a token."""
from importlib.util import find_spec

from huggingface_hub import get_hf_file_metadata, hf_hub_url

from ml.models.extractors import get_hf_token


def main():
    token = get_hf_token()
    if not token:
        print("No Hugging Face login found. Run .venv/Scripts/hf.exe auth login locally.")
    for model in ("UNI", "CONCH"):
        repo = "MahmoodLab/" + model
        print("https://huggingface.co/" + repo)
        if token:
            try:
                get_hf_file_metadata(hf_hub_url(repo, "pytorch_model.bin"), token=token)
                print("Weight access confirmed.")
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                print("Unable to confirm weight access:", status or type(exc).__name__)
    if find_spec("conch") is None:
        print("CONCH library missing. Install the official MahmoodLab CONCH package after approval.")


if __name__ == "__main__":
    main()
