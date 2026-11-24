from typing import *
import os
os.environ['TOKENIZERS_PARALLELISM'] = 'true'
import torch
from transformers import AutoTokenizer, CLIPTextModel

from ....utils import dist_utils


class TextConditionedMixin:
    """
    Mixin for text-conditioned models.
    
    Args:
        text_cond_model: The text conditioning model.
    """
    def __init__(self, *args, text_cond_model: str = 'openai/clip-vit-large-patch14', **kwargs):
        super().__init__(*args, **kwargs)
        self.text_cond_model_name = text_cond_model
        self.text_cond_model = None     # the model is init lazily
        
    def _init_text_cond_model(self):
        """
        Initialize the text conditioning model.
        """
        with dist_utils.local_master_first():
            try:
                model = CLIPTextModel.from_pretrained(self.text_cond_model_name, local_files_only=True)
                tokenizer = AutoTokenizer.from_pretrained(self.text_cond_model_name, local_files_only=True)
            except Exception:
                model = CLIPTextModel.from_pretrained(self.text_cond_model_name)
                tokenizer = AutoTokenizer.from_pretrained(self.text_cond_model_name)
        model.eval()
        model = model.cuda()
        self.text_cond_model = {
            'model': model,
            'tokenizer': tokenizer,
            'pooled_cache': {},
        }
        self.text_cond_model['null_cond'] = self.encode_text([''])
        
    @torch.no_grad()
    def encode_text(self, text: List[str]) -> torch.Tensor:
        """
        Encode the text.
        """
        assert isinstance(text, list) and isinstance(text[0], str), "TextConditionedMixin only supports list of strings as cond"
        if self.text_cond_model is None:
            self._init_text_cond_model()
        encoding = self.text_cond_model['tokenizer'](text, max_length=77, padding='max_length', truncation=True, return_tensors='pt')
        tokens = encoding['input_ids'].cuda()
        embeddings = self.text_cond_model['model'](input_ids=tokens).last_hidden_state
        return embeddings

    @torch.no_grad()
    def encode_text_pooled(self, text: List[str]) -> torch.Tensor:
        assert isinstance(text, list) and isinstance(text[0], str), "TextConditionedMixin only supports list of strings as cond"
        if self.text_cond_model is None:
            self._init_text_cond_model()
        encoding = self.text_cond_model['tokenizer'](text, max_length=77, padding='max_length', truncation=True, return_tensors='pt')
        tokens = encoding['input_ids'].cuda()
        outputs = self.text_cond_model['model'](input_ids=tokens)
        pooled = getattr(outputs, 'pooler_output', None)
        if pooled is None:
            pooled = outputs.last_hidden_state[:, 0]
        return pooled

    @torch.no_grad()
    def _materialize_geo_token_semantics(self, geo_token_semantics):
        if geo_token_semantics is None or not isinstance(geo_token_semantics, dict):
            return geo_token_semantics
        if 'label_embeddings' in geo_token_semantics and torch.is_tensor(geo_token_semantics['label_embeddings']):
            return geo_token_semantics
        label_texts = geo_token_semantics.get('label_texts')
        if not isinstance(label_texts, list):
            return geo_token_semantics

        if self.text_cond_model is None:
            self._init_text_cond_model()
        cache = self.text_cond_model.setdefault('pooled_cache', {})
        text_model = self.text_cond_model['model']
        batch_size = len(label_texts)
        max_labels = max((len(items) for items in label_texts), default=0)
        text_dim = int(text_model.config.hidden_size)
        label_embeddings = torch.zeros((batch_size, max_labels, text_dim), device=text_model.device, dtype=text_model.dtype)

        missing = []
        for items in label_texts:
            for phrase in items:
                phrase = str(phrase)
                if phrase and phrase not in cache:
                    missing.append(phrase)
        if missing:
            unique_missing = list(dict.fromkeys(missing))
            encoded = self.encode_text_pooled(unique_missing)
            for phrase, embedding in zip(unique_missing, encoded):
                cache[phrase] = embedding.detach()

        for batch_idx, items in enumerate(label_texts):
            for label_idx, phrase in enumerate(items):
                phrase = str(phrase)
                if phrase:
                    label_embeddings[batch_idx, label_idx] = cache[phrase].to(device=text_model.device, dtype=text_model.dtype)

        materialized = dict(geo_token_semantics)
        materialized['label_embeddings'] = label_embeddings
        return materialized
        
    def get_cond(self, cond, **kwargs):
        """
        Get the conditioning data.
        """
        cond = self.encode_text(cond)
        if 'geo_token_semantics' in kwargs:
            kwargs['geo_token_semantics'] = self._materialize_geo_token_semantics(kwargs.get('geo_token_semantics'))
        kwargs['neg_cond'] = self.text_cond_model['null_cond'].repeat(cond.shape[0], 1, 1)
        cond = super().get_cond(cond, **kwargs)
        return cond
    
    def get_inference_cond(self, cond, **kwargs):
        """
        Get the conditioning data for inference.
        """
        cond = self.encode_text(cond)
        if 'geo_token_semantics' in kwargs:
            kwargs['geo_token_semantics'] = self._materialize_geo_token_semantics(kwargs.get('geo_token_semantics'))
        kwargs['neg_cond'] = self.text_cond_model['null_cond'].repeat(cond.shape[0], 1, 1)
        cond = super().get_inference_cond(cond, **kwargs)
        return cond
