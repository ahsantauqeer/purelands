import torch

from chat_format import prompt_ids, reply, stream_text
from config import model_config
from model import GPT


def test_stream_text_matches_reply():
    torch.manual_seed(0)
    m = GPT(model_config("debug")).eval()
    ids = prompt_ids([], "Hello there")
    torch.manual_seed(1)
    full = reply(m, ids, max_new_tokens=40)
    torch.manual_seed(1)
    streamed = "".join(stream_text(m, ids, max_new_tokens=40))
    assert streamed == full
