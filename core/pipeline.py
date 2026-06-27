import logging
import torch
from model import custom_generate

logger = logging.getLogger(__name__)


class LMDDPipeline:
    def __init__(self, model, processor, ara, lime, mad, avcr):
        self.model = model
        self.processor = processor
        self.ara = ara
        self.lime = lime
        self.mad = mad
        self.avcr = avcr

    def generate(self, image, question, max_new_tokens=256):
        if isinstance(image, torch.Tensor):
            image = image.to(self.model.device) if hasattr(self.model, "device") else image
            inputs = self.processor(
                text=question,
                return_tensors="pt",
            )
            inputs["pixel_values"] = image
        else:
            inputs = self.processor(
                images=image,
                text=question,
                return_tensors="pt",
            )
        if hasattr(self.model, "device"):
            inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        pipeline_ctx = {
            "image": image,
            "ara_ctx": [],
            "ara_amplified": False,
        }

        logger.info("Extracting MAD modality weights...")
        mad_inputs = {**inputs, "question": question}
        pipeline_ctx["mad_weights"] = self.mad.query_modality_weights(self.model, mad_inputs)
        logger.info("MAD weights: vision=%.3f, text=%.3f, both=%.3f",
                     pipeline_ctx["mad_weights"].get("vision", 0),
                     pipeline_ctx["mad_weights"].get("text", 0),
                     pipeline_ctx["mad_weights"].get("both", 0))

        logger.info("Running generation with ARA + LIME + MAD + AVCR...")
        output_ids = custom_generate(
            model=self.model,
            processor=self.processor,
            input_ids=inputs["input_ids"],
            pixel_values=inputs.get("pixel_values"),
            max_new_tokens=max_new_tokens,
            pipeline_ctx=pipeline_ctx,
            lime=self.lime,
            mad=self.mad,
            avcr=self.avcr,
        )

        self.ara.remove_intervention_hooks()
        logger.info("ARA intervention hooks removed.")

        decoded = self.processor.decode(output_ids, skip_special_tokens=True)
        return decoded
