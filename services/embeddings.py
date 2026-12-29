
import os

# Limit CPU thread usage
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

model = None


def _get_model():
    global model

    if model is None:
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(1)

        model = SentenceTransformer(
            "all-MiniLM-L6-v2",
            device="cpu"
        )

        model.eval()

    return model


def create_embeddings(chunks):
    if not chunks:
        raise ValueError("No text was extracted from the PDF.")

    return _get_model().encode(
        chunks,
        batch_size=2,
        show_progress_bar=False,
        convert_to_numpy=True,
        device="cpu"
    )
