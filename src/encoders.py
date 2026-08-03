import gymnasium as gym
import torch
from lightning import LightningModule
from sentence_transformers import SentenceTransformer
from torchvision import transforms
from transformers import (
    AutoImageProcessor,
    AutoTokenizer,
    Dinov2Model,
    ResNetForImageClassification,
    T5EncoderModel,
)

from src.type_aliases import ImgObs

gym.logger.set_level(40)


# * Text Encoders
# * --------------
class TextEncoder(LightningModule):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, sentences: list[str]) -> torch.Tensor:
        raise NotImplementedError


class CustomTextEncoder(TextEncoder):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, sentences: list[str]) -> torch.Tensor:
        raise NotImplementedError


class PreTrainedTextEncoder(TextEncoder):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, sentences: list[str]) -> torch.Tensor:
        raise NotImplementedError

    def _freeze(self) -> None:
        # * We set the model to evaluation mode
        self.model.eval()

        # * We disable gradient computation to prevent fine-tuning
        for param in self.model.parameters():
            param.requires_grad = False


class SentenceTransformerTextEncoder(PreTrainedTextEncoder):
    def __init__(
        self,
        load_from: str | None = "all-mpnet-base-v2",
    ) -> None:
        super().__init__()
        self.model = SentenceTransformer(load_from, device="cpu")

        self._freeze()

    def forward(self, sentences: list[str]) -> torch.Tensor:
        embeddings = self.model.encode(sentences, convert_to_tensor=True, show_progress_bar=False)
        embeddings = {
            "embeddings": embeddings.unsqueeze(1),
            "attention_mask": torch.tensor([1], dtype=torch.bool).repeat(embeddings.shape[0], 1),
        }
        return embeddings


class T5Encoder(PreTrainedTextEncoder):
    def __init__(
        self,
        load_from: str | None = "google-t5/t5-base",
    ) -> None:
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(load_from)
        self.model = T5EncoderModel.from_pretrained(load_from)

        self._freeze()

    def forward(self, sentences: list[str]) -> torch.Tensor:
        with torch.no_grad():
            input_ids = self.tokenizer(
                sentences,
                return_tensors="pt",
                max_length=35,
                padding="max_length",
                truncation=True,
            )
            input_ids = {k: v.to(self.device) for k, v in input_ids.items()}

            output = self.model(
                input_ids=input_ids["input_ids"],
                attention_mask=input_ids["attention_mask"],
            )
            embeddings = output.last_hidden_state

            embeddings = embeddings.cpu().detach()
            input_ids = {k: v.cpu().detach() for k, v in input_ids.items()}

            embeddings = {
                "embeddings": embeddings,
                "attention_mask": input_ids["attention_mask"],
            }

        return embeddings


text_encoders = {
    # * Yields sentence-level embeddings
    "sentence-transformer-pretrained": SentenceTransformerTextEncoder,
    # * Yield token-level embeddings (based on SentencePieces)
    "t5-pretrained": T5Encoder,
}


# * Image Encoders
# * ----------------


class ImageEncoder(LightningModule):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, obss: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class CustomImageEncoder(ImageEncoder):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, obss: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def transform_image(self, img: ImgObs) -> torch.Tensor:
        raise NotImplementedError


class CustomCNNImageEncoder(CustomImageEncoder):
    def __init__(
        self,
    ) -> None:
        super().__init__()
        # * Adapted from https://github.com/lcswillems/rl-starter-files/blob/master/model.py
        self.cnn = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, (2, 2)),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d((2, 2)),
            torch.nn.Conv2d(16, 32, (2, 2)),
            torch.nn.ReLU(),
            torch.nn.Conv2d(32, 64, (2, 2)),
            torch.nn.ReLU(),
            torch.nn.Flatten(),
        )

    def forward(self, img_obss: torch.Tensor) -> torch.Tensor:
        return self.cnn(img_obss)

    def transform_image(self, img: ImgObs) -> torch.Tensor:
        # * transforms.ToTensor() converts the images in the sequence to tensors in range [0, 1]
        # * transforms.Normalize((0.5,), (0.5,)) normalizes the images to range [-1, 1]
        return transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])(
            img
        )


class PreTrainedImageEncoder(ImageEncoder):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, obss: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _freeze(self) -> None:
        # * We set the model to evaluation mode
        self.model.eval()

        # * We disable gradient computation to prevent fine-tuning
        for param in self.model.parameters():
            param.requires_grad = False


class DINOV2ImageEncoder(PreTrainedImageEncoder):
    def __init__(
        self,
        load_from: str = "facebook/dinov2-base",
    ) -> None:
        super().__init__()
        self.image_processor = AutoImageProcessor.from_pretrained(load_from)
        self.model = Dinov2Model.from_pretrained(load_from)

        self._freeze()

    def forward(self, img_obss: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class DINOV2CLSImageEncoder(DINOV2ImageEncoder):
    def __init__(
        self,
        load_from: str = "facebook/dinov2-base",
    ) -> None:
        super().__init__(load_from)

    def forward(self, img_obss: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            input = self.image_processor(images=img_obss, return_tensors="pt")
            output = self.model(**input)
            # * We extract the representations for the CLS token (so that we get 1 token representation per image)
            embeddings = output.last_hidden_state[:, 0, :]
        return embeddings.cpu().detach()


class DINOV2PatchesImageEncoder(DINOV2ImageEncoder):
    def __init__(
        self,
        load_from: str = "facebook/dinov2-base",
    ) -> None:
        super().__init__(load_from)

    def forward(self, img_obss: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            input = self.image_processor(images=img_obss, return_tensors="pt")
            output = self.model(**input)
            # * We retain the representations for th CLS token and the patch tokens (so we get patch_size ** 2 + 1 token representations per image)
            embeddings = output.last_hidden_state
        return embeddings.cpu().detach()


class ResNetImageEncoder(PreTrainedImageEncoder):
    def __init__(
        self,
        load_from: str = "microsoft/resnet-50",
    ) -> None:
        super().__init__()
        self.image_processor = AutoImageProcessor.from_pretrained(load_from)
        self.model = ResNetForImageClassification.from_pretrained(load_from).resnet

        self._freeze()

    def forward(self, img_obss: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            input = self.image_processor(images=img_obss, return_tensors="pt")
            output = self.model(**input).last_hidden_state
            pooled_output = self.model.pooler(output)
            embeddings = pooled_output.view(pooled_output.size(0), -1)
        return embeddings.cpu().detach()


image_encoders = {
    # * Trains concurrently with the policy
    "cnn-scratch": CustomCNNImageEncoder,
    # * Used to get representations from pre-trained models (specifically DINOv2)
    "dinov2cls-pretrained": DINOV2CLSImageEncoder,
    "dinov2patches-pretrained": DINOV2PatchesImageEncoder,
    "resnet-pretrained": ResNetImageEncoder,
}
