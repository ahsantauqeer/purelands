from chat_format import encode_conversation, enc, prompt_ids
from finetune import pack
from model import EOT_TOKEN


def test_only_assistant_tokens_are_trained():
    msgs = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello there"}]
    ids, mask = encode_conversation(msgs)
    assert ids[0] == EOT_TOKEN and ids[-1] == EOT_TOKEN and len(ids) == len(mask)
    trained = [t for t, m in zip(ids, mask) if m]
    assert enc.decode(trained[:-1]) == " Hello there" and trained[-1] == EOT_TOKEN
    assert enc.decode([t for t, m in zip(ids, mask) if not m][1:]) == "User: Hi\n\nAssistant:"


def test_prompt_matches_training_prefix():
    hist = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    full, _ = encode_conversation(hist + [{"role": "user", "content": "Bye"}, {"role": "assistant", "content": "Ok"}])
    p = prompt_ids(hist, "Bye")
    assert full[:len(p)] == p


def test_pack_masks_prompts():
    e = [encode_conversation([{"role": "user", "content": "q " * 20}, {"role": "assistant", "content": "a " * 20}])
         for _ in range(10)]
    x, y = pack(e, 16)
    assert x.shape == y.shape and (y == -1).any() and (y != -1).any()
