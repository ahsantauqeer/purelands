from transformers import PretrainedConfig


class PureLandsConfig(PretrainedConfig):
    model_type = "purelands"

    def __init__(self, n_layer=16, d_model=896, n_head=14, d_mlp=2432, vocab_size=50304, block_size=1024,
                 rope_base=10000.0, norm_eps=1e-6, logit_softcap=30.0, bos_token_id=50256, eos_token_id=50256,
                 pad_token_id=50256, tie_word_embeddings=True, **kwargs):
        self.n_layer, self.d_model, self.n_head, self.d_mlp = n_layer, d_model, n_head, d_mlp
        self.vocab_size, self.block_size, self.rope_base = vocab_size, block_size, rope_base
        self.norm_eps, self.logit_softcap = norm_eps, logit_softcap
        # standard names, so generic tools can read them
        self.hidden_size, self.num_hidden_layers, self.num_attention_heads = d_model, n_layer, n_head
        self.intermediate_size, self.max_position_embeddings = d_mlp, block_size
        super().__init__(bos_token_id=bos_token_id, eos_token_id=eos_token_id, pad_token_id=pad_token_id,
                         tie_word_embeddings=tie_word_embeddings, **kwargs)
